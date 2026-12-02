"""OCR post-processing: reading order, duplicate suppression, text normalisation.

These operate on :class:`OCRLine` (quad + text + confidences in page pixel coordinates),
independent of the model that produced them.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from document_intelligence.ocr.geometry import intersection_over_smaller, polygon_iou

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    FloatArray = NDArray[np.float64]


@dataclass
class OCRLine:
    quad: FloatArray  # TL, TR, BR, BL in page pixels
    text_raw: str  # decoder output, unmodified
    text: str  # normalised (see normalize_text)
    det_score: float
    rec_score: float  # model-specific raw confidence (mean of first-frame char probs)
    char_scores: list[float] = field(default_factory=list)
    rec_score_min: float = 0.0
    rec_score_geo: float = 0.0
    language_model: str = ""  # recogniser model id
    flags: list[str] = field(default_factory=list)  # e.g. "dropped_duplicate", "low_conf"
    text_greedy: str = ""  # unbiased greedy decoding (raw recogniser output, EXP-004)
    # EXP-011: every change after recognition keeps the original ({field, original, new,
    # reason, calibrated_before, calibrated_after}); CLAUDE.md rule 3
    corrections: list[dict[str, Any]] = field(default_factory=list)

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        import numpy as np

        xs, ys = self.quad[:, 0], self.quad[:, 1]
        return float(np.min(xs)), float(np.min(ys)), float(np.max(xs)), float(np.max(ys))


# --------------------------------------------------------------------------- unicode

_WS = re.compile(r"\s+")


def normalize_text(s: str, form: Literal["NFC", "NFKC"] = "NFC") -> str:
    """Unicode normalisation for OCR output.

    * NFC re-composes Hangul conjoining jamo (U+1100–U+11FF) that the Korean dictionary can
      emit one by one (e.g. ``ᄒ ᅡ ᆫ`` -> ``한``) and canonical-equivalent sequences.
    * NFKC is *not* the default: it also folds compatibility characters (full-width digits,
      ㎡, ①, ﬁ), which changes document content. Offered for search-index use only.
    * Whitespace runs collapse to one space; leading/trailing whitespace is stripped.
    """
    return _WS.sub(" ", unicodedata.normalize(form, s)).strip()


# --------------------------------------------------------------------- reading order


def sort_reading_order(lines: list[OCRLine], *, overlap: float = 0.5) -> list[OCRLine]:
    """Top-to-bottom, left-to-right order with row grouping.

    Two lines belong to the same row if their vertical overlap is at least ``overlap`` × the
    smaller height. Rows are ordered by their mean centre y, lines within a row by left x.

    Compared with PP-OCR's ``SortQuadBoxes`` (sort by top-left y, then swap neighbours whose
    top-left y differs by < 10 px), this is scale-invariant (no pixel constant), so it gives
    the same order at 100 and 300 DPI. Multi-column layout is *not* handled here (needs
    layout analysis; ARCHITECTURE §3.7).
    """
    items = sorted(lines, key=lambda ln: (ln.bbox[1] + ln.bbox[3]) / 2)
    rows: list[list[OCRLine]] = []
    for ln in items:
        _, y0, _, y1 = ln.bbox
        placed = False
        for row in reversed(rows[-3:]):  # only recent rows can overlap
            ry0 = min(r.bbox[1] for r in row)
            ry1 = max(r.bbox[3] for r in row)
            inter = min(y1, ry1) - max(y0, ry0)
            hmin = min(y1 - y0, max(r.bbox[3] - r.bbox[1] for r in row))
            if hmin > 0 and inter >= overlap * hmin:
                row.append(ln)
                placed = True
                break
        if not placed:
            rows.append([ln])
    rows.sort(key=lambda r: sum((x.bbox[1] + x.bbox[3]) / 2 for x in r) / len(r))
    out: list[OCRLine] = []
    for r in rows:
        out.extend(sorted(r, key=lambda x: x.bbox[0]))
    return out


# ------------------------------------------------------------------ duplicates


def suppress_duplicates(lines: list[OCRLine], *, iou_thresh: float = 0.5,
                        containment_thresh: float = 0.9) -> tuple[list[OCRLine], list[OCRLine]]:
    """Remove duplicated detections of the same text.

    A pair is a duplicate if IoU >= ``iou_thresh``, or one quad lies ≥ ``containment_thresh``
    inside the other *and* the contained text is a substring of the container text. The line
    with the higher detection score (then longer text) is kept. DB rarely produces duplicates
    on its own; they appear when results of several passes (tiles, rotations, models) are
    merged, which is why this is a separate, testable step. Returns ``(kept, dropped)``.
    """
    order = sorted(range(len(lines)), key=lambda i: (-lines[i].det_score,
                                                     -len(lines[i].text)))
    kept: list[int] = []
    dropped: list[OCRLine] = []
    for i in order:
        a = lines[i]
        dup = False
        for j in kept:
            b = lines[j]
            ax0, ay0, ax1, ay1 = a.bbox
            bx0, by0, bx1, by1 = b.bbox
            if ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0:
                continue  # cheap reject
            if polygon_iou(a.quad, b.quad) >= iou_thresh:
                dup = True
            elif intersection_over_smaller(a.quad, b.quad) >= containment_thresh:
                small, big = (a, b) if _area(a) <= _area(b) else (b, a)
                dup = small.text.replace(" ", "") in big.text.replace(" ", "")
            if dup:
                break
        if dup:
            a.flags.append("dropped_duplicate")
            dropped.append(a)
        else:
            kept.append(i)
    return [lines[i] for i in sorted(kept)], dropped


def _area(ln: OCRLine) -> float:
    x0, y0, x1, y1 = ln.bbox
    return (x1 - x0) * (y1 - y0)


# --------------------------------------------------------------------- confidence


def page_confidence(lines: list[OCRLine]) -> float | None:
    """Character-weighted mean of line confidences (model-specific, uncalibrated)."""
    n = sum(len(ln.char_scores) for ln in lines)
    if n == 0:
        return None
    return sum(sum(ln.char_scores) for ln in lines) / n


def lines_to_text(lines: list[OCRLine]) -> str:
    """Plain text: one line per OCR line in the given order."""
    return "\n".join(ln.text for ln in lines if ln.text)
