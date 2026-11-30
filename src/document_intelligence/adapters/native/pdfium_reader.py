"""PDFium (pypdfium2) native reader: page features, native text lines, rendering.

Coordinates: character boxes are in PDF user space; they are mapped to *displayed* page
coordinates (page /Rotate applied) with ``FPDF_PageToDevice`` — verified against rendered
ink for 0/90/180/270 rotation — then normalized to UDR [0,1] top-left space.

This module performs no network access and executes no PDF JavaScript (PDFium does not run
JS unless a form environment is initialized, which we never do).
"""

from __future__ import annotations

import ctypes
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
import pypdfium2.raw as pc

from document_intelligence.core.ingest.guard import IngestLimits, InputTooLargeError
from document_intelligence.core.ingest.page_analyzer import (
    AnalyzerConfig,
    PageAnalysis,
    PageFeatures,
    analyze_page,
)
from document_intelligence.schemas.udr import BoundingBox

_DEV_SCALE = 32  # device grid resolution per point for PageToDevice integer output


@dataclass
class NativeChar:
    ch: str
    box: tuple[float, float, float, float]  # normalized display coords x0,y0,x1,y1
    visible: bool
    unicode_error: bool


@dataclass
class NativeLine:
    text: str
    bbox: BoundingBox
    chars: list[NativeChar] = field(default_factory=list)
    font_size: float | None = None


@dataclass
class PageContent:
    features: PageFeatures
    lines: list[NativeLine]
    image_boxes: list[BoundingBox]


@contextmanager
def open_pdf(src: str | Path | bytes, limits: IngestLimits | None = None,
             password: str | None = None) -> Iterator[Any]:
    limits = limits or IngestLimits()
    pdf = pdfium.PdfDocument(src if isinstance(src, bytes) else str(src), password=password)
    try:
        if len(pdf) > limits.max_pages:
            raise InputTooLargeError(f"{len(pdf)} pages > limit {limits.max_pages}")
        yield pdf
    finally:
        pdf.close()


def _clamp(v: float) -> float:
    return min(1.0, max(0.0, v))


class _Mapper:
    """User-space (pt) -> normalized displayed-page coordinates."""

    def __init__(self, page: Any) -> None:
        self.page = page
        self.w, self.h = page.get_size()  # displayed size (rotation applied)
        self.sx, self.sy = int(self.w * _DEV_SCALE), int(self.h * _DEV_SCALE)
        self._dx, self._dy = ctypes.c_int(), ctypes.c_int()

    def point(self, x: float, y: float) -> tuple[float, float]:
        pc.FPDF_PageToDevice(self.page.raw, 0, 0, self.sx, self.sy, 0, x, y,
                             self._dx, self._dy)
        return self._dx.value / self.sx, self._dy.value / self.sy

    def box(self, l: float, b: float, r: float, t: float) -> tuple[float, float, float, float]:  # noqa: E741
        p1, p2 = self.point(l, b), self.point(r, t)
        x0, x1 = sorted((p1[0], p2[0]))
        y0, y1 = sorted((p1[1], p2[1]))
        return _clamp(x0), _clamp(y0), _clamp(x1), _clamp(y1)


def _is_unicode_error(code: int, mapped_error: bool) -> bool:
    if mapped_error or code in (0xFFFD, 0):
        return True
    ch = chr(code)
    cat = unicodedata.category(ch)
    return cat in ("Co", "Cs") or (cat == "Cc" and ch not in "\t\r\n")


def _union_area(boxes: list[tuple[float, float, float, float]], grid: int = 100) -> float:
    """Approximate union area of normalized boxes on a grid (robust to overlaps)."""
    if not boxes:
        return 0.0
    cells = bytearray(grid * grid)
    for x0, y0, x1, y1 in boxes:
        for gy in range(int(y0 * grid), min(grid, int(y1 * grid) + 1)):
            row = gy * grid
            for gx in range(int(x0 * grid), min(grid, int(x1 * grid) + 1)):
                cells[row + gx] = 1
    return sum(cells) / (grid * grid)


def _estimate_columns(lines: list[NativeLine]) -> int:
    """2+ columns if a vertical gutter in the middle band separates >=3 lines on each side
    and no line crosses it."""
    narrow = [ln.bbox for ln in lines if ln.bbox.width < 0.6]
    if len(narrow) < 6:
        return 1
    for gx in [i / 100 for i in range(30, 71, 2)]:
        crossing = any(b.x0 < gx < b.x1 for b in (ln.bbox for ln in lines))
        if crossing:
            continue
        left = sum(1 for b in narrow if b.x1 <= gx)
        right = sum(1 for b in narrow if b.x0 >= gx)
        if left >= 3 and right >= 3:
            return 2
    return 1


def read_page(page: Any, page_index: int) -> PageContent:
    mapper = _Mapper(page)
    tp = page.get_textpage()
    try:
        n = tp.count_chars()
        chars: list[NativeChar | None] = []  # None = line break marker
        n_err = n_vis = n_invis = n_dup = 0
        prev: NativeChar | None = None
        textobj_visible: dict[int, bool] = {}
        for i in range(n):
            code = pc.FPDFText_GetUnicode(tp.raw, i)
            generated = bool(pc.FPDFText_IsGenerated(tp.raw, i))
            ch = chr(code) if code else ""
            if ch in ("\r", "\n"):
                if chars and chars[-1] is not None:
                    chars.append(None)
                continue
            if generated or ch.isspace() or not ch:
                if ch == " " and chars and chars[-1] is not None:
                    chars.append(NativeChar(" ", chars[-1].box, chars[-1].visible, False))
                continue
            obj = pc.FPDFText_GetTextObject(tp.raw, i)
            key = ctypes.cast(obj, ctypes.c_void_p).value or 0
            if key not in textobj_visible:
                mode = pc.FPDFTextObj_GetTextRenderMode(obj) if obj else 0
                textobj_visible[key] = mode != pc.FPDF_TEXTRENDERMODE_INVISIBLE
            visible = textobj_visible[key]
            box = mapper.box(*tp.get_charbox(i))
            err = _is_unicode_error(code, bool(pc.FPDFText_HasUnicodeMapError(tp.raw, i)))
            nc = NativeChar(ch, box, visible, err)
            if prev and prev.ch == ch and all(abs(a - b) < 0.002 for a, b in zip(
                    prev.box, box, strict=True)):
                n_dup += 1
            prev = nc
            chars.append(nc)
            n_err += err
            if visible:
                n_vis += 1
            else:
                n_invis += 1
        lines, order_viol, order_pairs = _group_lines(chars)
    finally:
        tp.close()

    image_boxes: list[BoundingBox] = []
    n_ruling = 0
    for obj in page.get_objects(max_depth=2):
        typ = pc.FPDFPageObj_GetType(obj.raw)
        if typ not in (pc.FPDF_PAGEOBJ_IMAGE, pc.FPDF_PAGEOBJ_PATH):
            continue
        x0, y0, x1, y1 = mapper.box(*obj.get_bounds())
        if typ == pc.FPDF_PAGEOBJ_IMAGE:
            if (x1 - x0) * (y1 - y0) > 1e-4:
                image_boxes.append(BoundingBox(x0=x0, y0=y0, x1=x1, y1=y1))
        elif min(x1 - x0, y1 - y0) < 0.004 and max(x1 - x0, y1 - y0) > 0.05:
            n_ruling += 1

    img_tuples = [(b.x0, b.y0, b.x1, b.y1) for b in image_boxes]
    visible_chars = [c for c in chars if c is not None and c.visible and c.ch != " "]
    on_images = sum(1 for c in visible_chars if any(
        b.x0 <= (c.box[0] + c.box[2]) / 2 <= b.x1 and b.y0 <= (c.box[1] + c.box[3]) / 2 <= b.y1
        for b in image_boxes))
    feats = PageFeatures(
        page_index=page_index, width_pt=mapper.w, height_pt=mapper.h,
        rotation=page.get_rotation(),
        n_chars=n_vis + n_invis, n_visible_chars=n_vis, n_invisible_chars=n_invis,
        n_unicode_errors=n_err, n_order_violations=order_viol, n_order_pairs=order_pairs,
        n_duplicate_chars=n_dup, n_lines=len(lines),
        text_area_ratio=round(_union_area([c.box for c in visible_chars]), 4),
        image_area_ratio=round(min(1.0, _union_area(img_tuples)), 4),
        n_images=len(image_boxes), n_ruling_lines=n_ruling,
        column_estimate=_estimate_columns(lines), visible_chars_on_images=on_images,
    )
    return PageContent(features=feats, lines=lines, image_boxes=image_boxes)


def _group_lines(chars: list[NativeChar | None]) -> tuple[list[NativeLine], int, int]:
    """Split the content-order char stream into lines and count within-line order
    violations (next glyph starting clearly left of the previous one on the same baseline)."""
    lines: list[NativeLine] = []
    cur: list[NativeChar] = []
    viol = pairs = 0

    def flush() -> None:
        nonlocal viol, pairs
        real = [c for c in cur if c.ch != " "]
        if real:
            x0 = min(c.box[0] for c in real)
            y0 = min(c.box[1] for c in real)
            x1 = max(c.box[2] for c in real)
            y1 = max(c.box[3] for c in real)
            bb = BoundingBox(x0=x0, y0=y0, x1=x1, y1=y1)
            text = "".join(c.ch for c in cur).strip()
            prev = lines[-1] if lines else None
            if prev is not None:
                h = max(prev.bbox.height, bb.height, 1e-4)
                dy = abs((bb.y0 + bb.y1) / 2 - (prev.bbox.y0 + prev.bbox.y1) / 2)
                same_baseline = dy < 0.5 * h
                if same_baseline:
                    pairs += 1
                    gap = bb.x0 - prev.bbox.x1
                    if bb.x0 < prev.bbox.x0 - 0.5 * h:
                        viol += 1  # backwards on the same baseline: broken order
                    elif -0.5 * h <= gap <= 3 * h:
                        # forward fragment of the same line (PDFium split it): merge
                        sep = " " if gap > 0.5 * h else ""
                        prev.text = prev.text + sep + text
                        prev.chars.extend(cur)
                        prev.bbox = BoundingBox(x0=min(prev.bbox.x0, x0), y0=min(prev.bbox.y0, y0),
                                                x1=max(prev.bbox.x1, x1), y1=max(prev.bbox.y1, y1))
                        cur.clear()
                        return
            lines.append(NativeLine(text=text, bbox=bb, chars=list(cur)))
        cur.clear()

    for c in chars:
        if c is None:
            flush()
            continue
        if cur and c.ch != " ":
            real = [x for x in cur if x.ch != " "]
            last = real[-1] if real else None
            if last is not None:
                # line band from all glyphs so far (small glyphs like ',' don't shrink it)
                ly0 = min(x.box[1] for x in real)
                ly1 = max(x.box[3] for x in real)
                h = max(ly1 - ly0, c.box[3] - c.box[1], 1e-4)
                same_line = abs((c.box[1] + c.box[3]) / 2 - (ly0 + ly1) / 2) < 0.75 * h
                if not same_line:
                    flush()
                else:
                    pairs += 1
                    if c.box[0] < last.box[0] - 0.5 * h:
                        viol += 1
        cur.append(c)
    flush()
    return lines, viol, pairs


def analyze_pdf(path: str | Path | bytes, limits: IngestLimits | None = None,
                cfg: AnalyzerConfig | None = None) -> list[PageAnalysis]:
    out = []
    with open_pdf(path, limits) as pdf:
        for i in range(len(pdf)):
            page = pdf[i]
            try:
                out.append(analyze_page(read_page(page, i).features, cfg))
            finally:
                page.close()
    return out


def render_page(page: Any, dpi: float, limits: IngestLimits | None = None) -> tuple[Any, float]:
    """Render a page to an RGB PIL image. Lowers DPI if the pixel limit would be exceeded.
    Returns (image, effective_dpi)."""
    limits = limits or IngestLimits()
    w, h = page.get_size()
    px = (w * dpi / 72) * (h * dpi / 72)
    if px > limits.max_image_pixels:
        dpi = dpi * (limits.max_image_pixels / px) ** 0.5
    img = page.render(scale=dpi / 72).to_pil().convert("RGB")
    return img, dpi
