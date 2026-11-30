"""Small synthetic PDFs/images for unit tests (generated on the fly; nothing committed).

Korean text uses ReportLab's built-in CID font (HYGothic-Medium, non-embedded), so no font
download is needed for unit tests.
"""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen import canvas

pdfmetrics.registerFont(UnicodeCIDFont("HYGothic-Medium"))
W, H = 595.0, 842.0


def native_pdf(path: Path, lines: list[str], *, font: str = "HYGothic-Medium",
               size: int = 12, x: float = 72, top: float = 770) -> Path:
    c = canvas.Canvas(str(path), pagesize=(W, H))
    c.setFont(font, size)
    y = top
    for ln in lines:
        c.drawString(x, y, ln)
        y -= size * 1.4
    c.showPage()
    c.save()
    return path


def two_column_pdf(path: Path) -> Path:
    c = canvas.Canvas(str(path), pagesize=(W, H))
    c.setFont("Helvetica", 10)
    for col_x in (60, 320):
        y = 780
        for i in range(12):
            c.drawString(col_x, y, f"Column text line {i} at x {int(col_x)}")
            y -= 14
    c.showPage()
    c.save()
    return path


def _text_image(text: str, size: tuple[int, int] = (1200, 300)) -> Image.Image:
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    for k in range(4):
        d.rectangle([40, 40 + k * 60, 1100, 70 + k * 60], fill="black")  # pseudo text bars
    d.text((10, 10), text, fill="black")
    return img


def scanned_pdf(path: Path) -> Path:
    """Image-only page (no text layer)."""
    img = _text_image("scan").resize((1240, 1754))
    img.save(path, format="PDF", resolution=150)
    return path


def ocr_layer_pdf(path: Path) -> Path:
    """Image covering the page + invisible text (typical OCR'd scan)."""
    from reportlab.lib.utils import ImageReader

    buf = io.BytesIO()
    _text_image("scan").save(buf, format="PNG")
    buf.seek(0)
    c = canvas.Canvas(str(path), pagesize=(W, H))
    c.drawImage(ImageReader(buf), 0, 0, width=W, height=H)
    t = c.beginText(72, 700)
    t.setTextRenderMode(3)
    t.setFont("Helvetica", 12)
    for i in range(5):
        t.textLine(f"hidden ocr text line {i}")
    c.drawText(t)
    c.showPage()
    c.save()
    return path


def hybrid_pdf(path: Path) -> Path:
    """Visible native text + a large embedded image."""
    from reportlab.lib.utils import ImageReader

    buf = io.BytesIO()
    _text_image("figure").save(buf, format="PNG")
    buf.seek(0)
    c = canvas.Canvas(str(path), pagesize=(W, H))
    c.setFont("Helvetica", 12)
    c.drawString(72, 780, "Report with an embedded scanned figure")
    c.drawString(72, 760, "The figure below is an image without text layer")
    c.drawImage(ImageReader(buf), 50, 200, width=495, height=500)
    c.showPage()
    c.save()
    return path


def table_pdf(path: Path) -> Path:
    c = canvas.Canvas(str(path), pagesize=(W, H))
    c.setFont("HYGothic-Medium", 11)
    c.drawString(72, 780, "거래명세서")
    x0, y0, cw, rh, rows, cols = 72, 740, 110, 22, 5, 4
    for r in range(rows + 1):
        c.line(x0, y0 - r * rh, x0 + cols * cw, y0 - r * rh)
    for k in range(cols + 1):
        c.line(x0 + k * cw, y0, x0 + k * cw, y0 - rows * rh)
    for r in range(rows):
        for k in range(cols):
            c.drawString(x0 + k * cw + 4, y0 - r * rh - 15, f"셀 {r}-{k}")
    c.showPage()
    c.save()
    return path


def blank_pdf(path: Path) -> Path:
    c = canvas.Canvas(str(path), pagesize=(W, H))
    c.showPage()
    c.save()
    return path


def fragmented_pdf(path: Path) -> Path:
    """Each glyph drawn separately in reverse x order inside one text object."""
    c = canvas.Canvas(str(path), pagesize=(W, H))
    t = c.beginText()
    t.setFont("Helvetica", 12)
    word = "Fragmented"
    xs = [72 + pdfmetrics.stringWidth(word[:i], "Helvetica", 12) for i in range(len(word))]
    for line in range(3):
        for i in reversed(range(len(word))):
            t.setTextOrigin(xs[i], 770 - line * 20)
            t.textOut(word[i])
    c.drawText(t)
    c.showPage()
    c.save()
    return path
