"""Page Analyzer: decide per page whether the native text layer can be trusted and which
processing path to take (PDF Fast Path, Phase 0 correction 2.4).

Pure logic over features extracted by an adapter (e.g. PDFium). Three independent outputs:

* ``text_source``      - where text comes from (native / ocr_layer / image_only / mixed / empty)
* ``layout_complexity`` - 0..1, independent of text source
* ``route``            - native_fast_path | native_plus_layout | hybrid | vision | empty

A text layer is never trusted just because it exists: unicode-mapping errors, scrambled glyph
order, invisible (prior-OCR) text and heavy duplication all disqualify or flag it.

Thresholds are initial values, not tuned; they are configurable and will be calibrated on the
evaluation set (recorded in an ADR when changed).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from document_intelligence.schemas.udr import TextSource

Route = Literal["native_fast_path", "native_plus_layout", "hybrid", "vision", "empty"]


class PageFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page_index: int
    width_pt: float
    height_pt: float
    rotation: int = 0
    n_chars: int = 0  # non-generated, non-whitespace
    n_visible_chars: int = 0
    n_invisible_chars: int = 0  # render mode 3 (typical of OCR'd scans)
    n_unicode_errors: int = 0  # unmapped glyphs, U+FFFD, private use, control chars
    n_order_violations: int = 0  # within-line backwards jumps (scrambled glyph order)
    n_order_pairs: int = 0
    n_duplicate_chars: int = 0  # same char drawn again at ~same position
    n_lines: int = 0
    text_area_ratio: float = 0.0
    image_area_ratio: float = 0.0  # union-approx of image objects / page area (capped 1)
    n_images: int = 0
    n_ruling_lines: int = 0  # thin path objects (table/grid hint)
    column_estimate: int = 1
    visible_chars_on_images: int = 0  # visible text overlapping image areas


class PageAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page_index: int
    text_source: TextSource
    layout_complexity: float = Field(ge=0.0, le=1.0)
    native_trusted: bool
    route: Route
    reasons: list[str]
    flags: list[str] = Field(default_factory=list)
    features: PageFeatures


@dataclass(frozen=True)
class AnalyzerConfig:
    min_chars_for_text: int = 5
    image_only_min_image_ratio: float = 0.02
    ocr_layer_invisible_ratio: float = 0.8
    max_unicode_error_ratio: float = 0.02
    max_order_violation_ratio: float = 0.10
    duplicate_flag_ratio: float = 0.20
    hybrid_image_ratio: float = 0.25
    complexity_threshold: float = 0.35
    table_ruling_lines: int = 6


def layout_complexity(f: PageFeatures, cfg: AnalyzerConfig) -> float:
    score = 0.0
    if f.column_estimate > 1:
        score += 0.4
    if f.n_ruling_lines >= cfg.table_ruling_lines:
        score += 0.35
    if f.image_area_ratio > 0.1:
        score += 0.15
    if f.n_lines > 80:
        score += 0.1
    return min(1.0, round(score, 3))


def analyze_page(f: PageFeatures, cfg: AnalyzerConfig | None = None) -> PageAnalysis:
    cfg = cfg or AnalyzerConfig()
    reasons: list[str] = []
    flags: list[str] = []
    cx = layout_complexity(f, cfg)

    def result(src: TextSource, trusted: bool, route: Route) -> PageAnalysis:
        return PageAnalysis(page_index=f.page_index, text_source=src, layout_complexity=cx,
                            native_trusted=trusted, route=route, reasons=reasons, flags=flags,
                            features=f)

    if f.n_chars < cfg.min_chars_for_text:
        if f.image_area_ratio >= cfg.image_only_min_image_ratio:
            reasons.append(f"no usable text layer ({f.n_chars} chars); images cover "
                           f"{f.image_area_ratio:.0%}")
            return result(TextSource.IMAGE_ONLY, False, "vision")
        if f.n_ruling_lines or f.n_chars:
            reasons.append("almost no text and no images: vector-only or near-blank page")
            return result(TextSource.IMAGE_ONLY, False, "vision")
        reasons.append("blank page")
        return result(TextSource.EMPTY, False, "empty")

    invisible_ratio = f.n_invisible_chars / f.n_chars
    if invisible_ratio >= cfg.ocr_layer_invisible_ratio:
        reasons.append(f"{invisible_ratio:.0%} of text is invisible (prior OCR layer); "
                       "not trusted, page processed as image")
        flags.append("prior_ocr_layer_available_as_candidate")
        return result(TextSource.OCR_LAYER, False, "vision")

    trusted = True
    err_ratio = f.n_unicode_errors / f.n_chars
    if err_ratio > cfg.max_unicode_error_ratio:
        trusted = False
        reasons.append(f"unicode mapping errors {err_ratio:.1%} > "
                       f"{cfg.max_unicode_error_ratio:.0%}")
    if f.n_order_pairs:
        ov = f.n_order_violations / f.n_order_pairs
        if ov > cfg.max_order_violation_ratio:
            trusted = False
            reasons.append(f"glyph order violations {ov:.1%} > "
                           f"{cfg.max_order_violation_ratio:.0%}")
    dup = f.n_duplicate_chars / f.n_chars
    if dup > cfg.duplicate_flag_ratio:
        flags.append(f"duplicate_glyphs_{dup:.0%}")  # fake bold / overprint: dedupe needed
    if f.visible_chars_on_images:
        flags.append("visible_text_over_images")

    if not trusted:
        reasons.append("native text layer rejected; page processed as image")
        return result(TextSource.NATIVE, False, "vision")

    if f.image_area_ratio >= cfg.hybrid_image_ratio:
        reasons.append(f"trusted text layer plus images covering {f.image_area_ratio:.0%}: "
                       "native text for text regions, vision for image regions")
        return result(TextSource.MIXED, True, "hybrid")

    if cx >= cfg.complexity_threshold:
        reasons.append(f"trusted text layer; layout complexity {cx:.2f} >= "
                       f"{cfg.complexity_threshold}: run layout detection, keep native text")
        return result(TextSource.NATIVE, True, "native_plus_layout")

    reasons.append(f"trusted text layer; simple layout ({cx:.2f}): native fast path, "
                   "no rendering/OCR")
    return result(TextSource.NATIVE, True, "native_fast_path")
