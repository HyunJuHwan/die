"""Native PDF Fast Path: build UDR from the PDF text layer where it can be trusted.

Per page, the Page Analyzer decides the route:
* ``native_fast_path``   - regions from the text layer; no rendering, no OCR.
* ``native_plus_layout`` - native text kept, but layout detection is required for structure
                           (multi-column/tables). Without a layout adapter, regions are
                           emitted with reading order from simple geometry and the page is
                           flagged ``layout_pending``.
* ``hybrid``             - native text for text regions; image regions need vision
                           (flagged ``vision_pending`` until an OCR adapter is configured).
* ``vision``             - no trusted text: page needs OCR/VLM. Without such an adapter the
                           page has no regions and the trace step outcome is ``skipped``.
* ``empty``              - nothing to do.

Nothing is guessed: pages that need components not yet configured are explicitly marked.
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path

from document_intelligence import __version__
from document_intelligence.adapters.native.pdfium_reader import (
    NativeLine,
    PageContent,
    open_pdf,
    read_page,
)
from document_intelligence.core.ingest.guard import IngestLimits, inspect_file
from document_intelligence.core.ingest.page_analyzer import AnalyzerConfig, analyze_page
from document_intelligence.core.language.infer import infer_languages
from document_intelligence.core.language.script import detect_scripts, dominant_direction
from document_intelligence.schemas.udr import (
    BoundingBox,
    Document,
    Page,
    PdfKind,
    ProcessingTrace,
    Provenance,
    Region,
    RegionType,
    RuntimeInfo,
    ScriptEvidence,
    SourceInfo,
    TextContent,
    TextOrigin,
    TextSource,
    TextSpan,
    TraceStep,
)

PRODUCER = "pipeline.native.pdfium"


def _group_paragraphs(lines: list[NativeLine]) -> list[list[NativeLine]]:
    """Consecutive (content-order) lines with similar left edge and small vertical gap."""
    paras: list[list[NativeLine]] = []
    for ln in lines:
        if paras:
            last = paras[-1][-1]
            h = max(last.bbox.height, 1e-4)
            gap = ln.bbox.y0 - last.bbox.y1
            if -0.5 * h <= gap <= 1.2 * h and abs(ln.bbox.x0 - paras[-1][0].bbox.x0) < 0.05:
                paras[-1].append(ln)
                continue
        paras.append([ln])
    return paras


def _aggregate_scripts(texts: list[str]) -> list[ScriptEvidence]:
    return detect_scripts("\n".join(texts))


def _regions_from_lines(content: PageContent, page_index: int, step_id: str,
                        hints: list[str] | None) -> list[Region]:
    regions: list[Region] = []
    visible_lines = [ln for ln in content.lines if any(c.visible for c in ln.chars)]
    paras = _group_paragraphs(visible_lines)
    if content.features.column_estimate <= 1:
        # single column: geometric order (top-to-bottom, then left-to-right)
        paras.sort(key=lambda p: (round(p[0].bbox.y0, 3), p[0].bbox.x0))
    # multi-column: keep content-stream order (usually column order). This is a heuristic
    # until a layout model provides reading order (page is flagged layout_pending).
    for k, para in enumerate(paras):
        rid = f"p{page_index}-r{k}"
        spans = [
            TextSpan(
                id=f"{rid}-s{j}",
                text=TextContent(raw=ln.text,
                                 normalized=" ".join(ln.text.split()) or None),
                bbox=ln.bbox, origin=TextOrigin.NATIVE_LAYER,
                provenance=Provenance(producer=PRODUCER, step_id=step_id),
            )
            for j, ln in enumerate(para)
        ]
        bb = BoundingBox(x0=min(s.bbox.x0 for s in spans if s.bbox),
                         y0=min(s.bbox.y0 for s in spans if s.bbox),
                         x1=max(s.bbox.x1 for s in spans if s.bbox),
                         y1=max(s.bbox.y1 for s in spans if s.bbox))
        text = "\n".join(ln.text for ln in para)
        scripts = detect_scripts(text)
        langs = infer_languages(scripts, hints)
        regions.append(Region(
            id=rid, page_index=page_index, type=RegionType.PARAGRAPH, bbox=bb, spans=spans,
            scripts=scripts, languages=langs, direction=dominant_direction(scripts),
            language=langs[0].language if len(langs) == 1 and langs[0].language != "und"
            else None,
            reading_order=k, provenance=Provenance(producer=PRODUCER, step_id=step_id),
        ))
    return regions


def _pdf_kind(sources: list[TextSource], complexities: list[float]) -> PdfKind:
    if not sources:
        return PdfKind.UNKNOWN
    s = set(sources) - {TextSource.EMPTY}
    if not s:
        return PdfKind.UNKNOWN
    if s <= {TextSource.IMAGE_ONLY, TextSource.OCR_LAYER}:
        return PdfKind.SCANNED
    if s == {TextSource.NATIVE}:
        return PdfKind.COMPLEX_LAYOUT if max(complexities) >= 0.35 else PdfKind.NATIVE_TEXT
    if TextSource.MIXED in s and len(s) == 1:
        return PdfKind.IMAGE_HEAVY
    return PdfKind.HYBRID


def parse_native(path: str | Path, *, languages: list[str] | None = None,
                 limits: IngestLimits | None = None,
                 cfg: AnalyzerConfig | None = None) -> Document:
    """Run ingest guard + page analysis + native extraction. In-process; wrap with
    ``runtime.isolation.run_isolated`` for untrusted input."""
    limits = limits or IngestLimits()
    info = inspect_file(path, limits)
    if info.media_type != "application/pdf":
        raise ValueError(f"parse_native expects a PDF, got {info.media_type}")
    from importlib.metadata import version

    run_id = uuid.uuid4().hex[:12]
    rt = RuntimeInfo(runtime="pypdfium2", runtime_version=version("pypdfium2"),
                     requested_device="cpu", execution_provider="cpu")
    trace = ProcessingTrace(run_id=run_id, engine_version=__version__)
    pages: list[Page] = []
    with open_pdf(info.path, limits) as pdf:
        n_pages = len(pdf)
        for i in range(n_pages):
            t0 = time.perf_counter()
            page = pdf[i]
            try:
                content = read_page(page, i)
            finally:
                page.close()
            analysis = analyze_page(content.features, cfg)
            step_id = f"analyze-p{i}"
            trace.steps.append(TraceStep(
                step_id=step_id, component="core.ingest.page_analyzer", action="route_page",
                target_ids=[f"page-{i}"], decision=analysis.route,
                reason="; ".join(analysis.reasons), runtime=rt,
                duration_ms=round((time.perf_counter() - t0) * 1000, 3),
                details={"text_source": analysis.text_source.value,
                         "layout_complexity": analysis.layout_complexity,
                         "flags": analysis.flags},
            ))
            regions: list[Region] = []
            pending: list[str] = []
            if analysis.route in ("native_fast_path", "native_plus_layout", "hybrid"):
                regions = _regions_from_lines(content, i, step_id, languages)
                if analysis.route == "native_plus_layout":
                    pending.append("layout_pending")
                if analysis.route == "hybrid":
                    pending.append("vision_pending")
            elif analysis.route == "vision":
                pending.append("vision_pending")
                trace.steps.append(TraceStep(
                    step_id=f"recognize-p{i}", component=PRODUCER, action="recognize",
                    target_ids=[f"page-{i}"], outcome="skipped",
                    reason="page requires OCR/VLM; no recognition adapter configured"))
            texts = [r.text for r in regions]
            scripts = _aggregate_scripts(texts)
            f = content.features
            pages.append(Page(
                index=i, width_pt=f.width_pt, height_pt=f.height_pt,
                rotation=f.rotation if f.rotation in (0, 90, 180, 270) else 0,
                has_text_layer=f.n_chars > 0, text_source=analysis.text_source,
                layout_complexity=analysis.layout_complexity,
                analysis={"route": analysis.route, "native_trusted": analysis.native_trusted,
                          "reasons": analysis.reasons, "flags": analysis.flags,
                          "pending": pending, "features": f.model_dump()},
                scripts=scripts, languages=infer_languages(scripts, languages),
                regions=regions,
            ))
    all_scripts = _aggregate_scripts([r.text for p in pages for r in p.regions])
    doc = Document(
        id=info.sha256[:16],
        source=SourceInfo(sha256=info.sha256, media_type=info.media_type,
                          size_bytes=info.size_bytes, page_count=n_pages,
                          pdf_kind=_pdf_kind([p.text_source for p in pages],
                                             [p.layout_complexity or 0 for p in pages])),
        scripts=all_scripts, languages=infer_languages(all_scripts, languages),
        pages=pages, trace=trace,
    )
    return doc
