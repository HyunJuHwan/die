"""Synthetic smoke-test document generator with exact ground truth.

**Synthetic data only.** Used for functional checks of the pipeline and metrics. Results on
it must never be presented as real-document performance.

Text content is generated from small built-in word lists (no third-party corpus). Fonts:
NanumGothic (SIL OFL 1.1), fetched by ``scripts/fetch_assets.py`` and verified by hash.

Determinism: ReportLab runs in ``invariant`` mode, Pillow PDFs get fixed dates, and all
randomness uses ``random.Random(seed)``. The same seed gives byte-identical files.
"""

from __future__ import annotations

import io
import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageFilter
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from document_intelligence.evaluation.groundtruth import (
    GTBlock,
    GTCell,
    GTDocument,
    GTLine,
    GTPage,
    GTTable,
)
from document_intelligence.schemas.udr import BoundingBox, RegionType

GENERATOR = "docintel-synth/0.1"
FIXED_DATE = datetime(2026, 1, 1)
A4 = (595.0, 842.0)
FONT, FONT_B = "NanumGothic", "NanumGothic-Bold"

KO_WORDS = ["정부", "기관", "문서", "처리", "결과", "보고", "계획", "예산", "집행", "현황", "사업", "추진", "일정", "검토", "의견", "승인", "요청", "관련", "법령", "개정", "시행", "안내", "협조", "부탁", "담당", "부서", "연락처", "주민", "서비스", "개선", "방안", "회의", "자료", "분기", "실적", "목표", "달성", "지원", "대상", "신청", "접수", "기간", "확인", "절차", "변경", "사항", "공지"]
EN_WORDS = ["the", "report", "describes", "budget", "results", "for", "the", "quarter", "and", "outlines", "the", "plan", "for", "service", "improvements", "including", "schedule", "review", "approval", "process", "contact", "department", "policy", "update", "meeting", "notes", "target", "performance", "support", "application", "period", "confirmation", "change", "notice"]
ITEMS_KO = ["사무용품", "복사용지", "토너", "노트북", "모니터", "의자", "책상", "케이블", "마우스"]


def register_fonts(font_dir: Path) -> None:
    if FONT in pdfmetrics.getRegisteredFontNames():
        return
    pdfmetrics.registerFont(TTFont(FONT, str(font_dir / "NanumGothic-Regular.ttf")))
    pdfmetrics.registerFont(TTFont(FONT_B, str(font_dir / "NanumGothic-Bold.ttf")))


def _sentence(rng: random.Random, words: tuple[str, ...] | list[str], n: int) -> str:
    return " ".join(rng.choice(words) for _ in range(n))


def _text_for(lang: str, rng: random.Random, n: int) -> str:
    if lang == "ko":
        return _sentence(rng, KO_WORDS, n) + "."
    if lang == "en":
        s = _sentence(rng, EN_WORDS, n)
        return s[0].upper() + s[1:] + "."
    # mixed: alternate Korean and English chunks
    parts = [(_sentence(rng, KO_WORDS, 3) if i % 2 == 0 else _sentence(rng, EN_WORDS, 3))
             for i in range(max(2, n // 3))]
    return " ".join(parts) + "."


# ----------------------------------------------------------------- page builder


@dataclass
class PageBuilder:
    c: canvas.Canvas
    w: float
    h: float
    blocks: list[GTBlock] = field(default_factory=list)
    tables: list[GTTable] = field(default_factory=list)
    order: int = 0

    def _bbox(self, x0: float, top: float, x1: float, bottom: float) -> BoundingBox:
        # pt coords with y measured from page top
        return BoundingBox.from_absolute(x0, top, x1, bottom, self.w, self.h)

    def line(self, x: float, top: float, s: str, size: float, bold: bool = False) -> GTLine:
        font = FONT_B if bold else FONT
        asc, desc = pdfmetrics.getAscentDescent(font, size)
        base = top + asc
        self.c.setFont(font, size)
        self.c.drawString(x, self.h - base, s)
        width = pdfmetrics.stringWidth(s, font, size)
        return GTLine(text=s, bbox=self._bbox(x, top, x + width, base - desc))

    def wrap(self, text: str, width: float, size: float, bold: bool = False) -> list[str]:
        font = FONT_B if bold else FONT
        lines: list[str] = []
        cur = ""
        for word in text.split():
            cand = f"{cur} {word}".strip()
            if pdfmetrics.stringWidth(cand, font, size) <= width or not cur:
                cur = cand
            else:
                lines.append(cur)
                cur = word
        if cur:
            lines.append(cur)
        return lines

    def block(self, bid: str, rtype: RegionType, x: float, top: float, width: float, text: str,
              size: float, *, bold: bool = False, lang: str | None = None,
              in_order: bool = True, leading: float = 1.45) -> float:
        """Draw wrapped text; returns the y (from top) below the block."""
        gls = []
        y = top
        for ln in self.wrap(text, width, size, bold):
            gls.append(self.line(x, y, ln, size, bold))
            y += size * leading
        bb = BoundingBox(x0=min(g.bbox.x0 for g in gls), y0=min(g.bbox.y0 for g in gls),
                         x1=max(g.bbox.x1 for g in gls), y1=max(g.bbox.y1 for g in gls))
        ro = None
        if in_order:
            ro = self.order
            self.order += 1
        self.blocks.append(GTBlock(id=bid, type=rtype, bbox=bb, text="\n".join(
            g.text for g in gls), reading_order=ro, language=lang, lines=gls))
        return y

    def table(self, bid: str, x: float, top: float, col_w: list[float], rows: list[list[str]],
              size: float = 9, row_h: float = 20, header_rows: int = 1,
              merges: dict[tuple[int, int], int] | None = None) -> float:
        """Grid table. ``merges`` maps (row, col) -> col_span for horizontally merged cells."""
        merges = merges or {}
        n_rows, n_cols = len(rows), len(col_w)
        xs = [x]
        for cw in col_w:
            xs.append(xs[-1] + cw)
        cells: list[GTCell] = []
        gls: list[GTLine] = []
        covered: set[tuple[int, int]] = set()
        self.c.setLineWidth(0.6)
        for r in range(n_rows):
            y_top = top + r * row_h
            self.c.line(xs[0], self.h - y_top, xs[-1], self.h - y_top)
            c_ = 0
            while c_ < n_cols:
                if (r, c_) in covered:
                    c_ += 1
                    continue
                span = merges.get((r, c_), 1)
                for k in range(span):
                    covered.add((r, c_ + k))
                text = rows[r][c_]
                if text:
                    gls.append(self.line(xs[c_] + 4, y_top + (row_h - size) / 2 - 1, text, size,
                                         bold=r < header_rows))
                cells.append(GTCell(row=r, col=c_, col_span=span, text=text,
                                    is_header=r < header_rows))
                if c_ > 0:
                    self.c.line(xs[c_], self.h - y_top, xs[c_], self.h - y_top - row_h)
                c_ += span
        bottom = top + n_rows * row_h
        self.c.line(xs[0], self.h - bottom, xs[-1], self.h - bottom)
        self.c.line(xs[0], self.h - top, xs[0], self.h - bottom)
        self.c.line(xs[-1], self.h - top, xs[-1], self.h - bottom)
        bb = self._bbox(xs[0], top, xs[-1], bottom)
        self.blocks.append(GTBlock(id=bid, type=RegionType.TABLE, bbox=bb, reading_order=self.order,
                                   text="\n".join(g.text for g in gls), lines=gls))
        self.order += 1
        self.tables.append(GTTable(block_id=bid, n_rows=n_rows, n_cols=n_cols, cells=cells))
        return bottom

    def page_number(self, n: int) -> None:
        g = self.line(self.w / 2 - 5, self.h - 40, str(n), 9)
        self.blocks.append(GTBlock(id=f"pn{n}", type=RegionType.PAGE_NUMBER, bbox=g.bbox,
                                   text=g.text, lines=[g]))

    def gt_page(self, index: int) -> GTPage:
        return GTPage(index=index, width_pt=self.w, height_pt=self.h, blocks=self.blocks,
                      tables=self.tables)


def _new_canvas(size: tuple[float, float]) -> tuple[canvas.Canvas, io.BytesIO]:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=size, invariant=1)
    c.setTitle("synthetic")
    return c, buf


# --------------------------------------------------------------- document kinds


def _kind_text(lang: str) -> Callable[[random.Random], tuple[bytes, list[GTPage], dict[str, str]]]:
    def make(rng: random.Random) -> tuple[bytes, list[GTPage], dict[str, str]]:
        c, buf = _new_canvas(A4)
        pb = PageBuilder(c, *A4)
        title = {"ko": "업무 처리 결과 보고서", "en": "Quarterly Service Report",
                 "mixed": "업무 보고서 Service Report"}[lang]
        y = pb.block("title", RegionType.TITLE, 72, 72, 450, title, 18, bold=True,
                     lang=None if lang == "mixed" else lang)
        y += 14
        for i in range(4):
            y = pb.block(f"para{i}", RegionType.PARAGRAPH, 72, y, 450,
                         _text_for(lang, rng, 22), 11,
                         lang=None if lang == "mixed" else lang) + 10
        pb.page_number(1)
        c.showPage()
        c.save()
        return buf.getvalue(), [pb.gt_page(0)], {}
    return make


def _kind_table(rng: random.Random) -> tuple[bytes, list[GTPage], dict[str, str]]:
    c, buf = _new_canvas(A4)
    pb = PageBuilder(c, *A4)
    y = pb.block("title", RegionType.TITLE, 72, 72, 450, "분기별 예산 집행 현황", 16, bold=True,
                 lang="ko") + 10
    y = pb.block("intro", RegionType.PARAGRAPH, 72, y, 450, _text_for("ko", rng, 18), 10,
                 lang="ko") + 12
    rows = [["구분", "예산", "", "비고"], ["", "계획", "집행", ""]]
    for _ in range(5):
        a, b = rng.randint(10, 99) * 100, rng.randint(10, 99) * 100
        rows.append([rng.choice(KO_WORDS), f"{a:,}", f"{b:,}", rng.choice(["정상", "지연", "-"])])
    y = pb.table("table0", 72, y, [110, 100, 100, 110], rows, header_rows=2,
                 merges={(0, 1): 2}) + 14
    pb.block("outro", RegionType.PARAGRAPH, 72, y, 450, _text_for("ko", rng, 16), 10, lang="ko")
    pb.page_number(1)
    c.showPage()
    c.save()
    return buf.getvalue(), [pb.gt_page(0)], {}


def _kind_invoice(rng: random.Random) -> tuple[bytes, list[GTPage], dict[str, str]]:
    c, buf = _new_canvas(A4)
    pb = PageBuilder(c, *A4)
    y = pb.block("title", RegionType.TITLE, 230, 60, 200, "거래명세서", 20, bold=True,
                 lang="ko") + 10
    date = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    supplier = rng.choice(["가나상사", "다라물산", "마바테크"])
    y = pb.block("kv", RegionType.KEY_VALUE, 72, y, 450,
                 f"공급자: {supplier} 거래일자: {date}", 10, lang="ko") + 10
    rows = [["품목", "수량", "단가", "금액"]]
    total = 0
    for _ in range(rng.randint(3, 6)):
        q, p = rng.randint(1, 20), rng.randint(5, 300) * 100
        total += q * p
        rows.append([rng.choice(ITEMS_KO), str(q), f"{p:,}", f"{q * p:,}"])
    y = pb.table("items", 72, y, [150, 70, 110, 120], rows) + 12
    pb.block("total", RegionType.KEY_VALUE, 330, y, 200, f"합계 {total:,}원", 12, bold=True,
             lang="ko")
    c.showPage()
    c.save()
    return buf.getvalue(), [pb.gt_page(0)], {"supplier": supplier, "date": date,
                                             "total": f"{total:,}원"}


def _kind_receipt(rng: random.Random) -> tuple[bytes, list[GTPage], dict[str, str]]:
    size = (227.0, 520.0)  # 80 mm roll
    c, buf = _new_canvas(size)
    pb = PageBuilder(c, *size)
    store = rng.choice(["행복마트", "Good Store 편의점", "서울카페"])
    y = pb.block("store", RegionType.TITLE, 20, 20, 190, store, 13, bold=True) + 8
    total = 0
    for i in range(rng.randint(3, 6)):
        price = rng.randint(5, 150) * 100
        total += price
        name = rng.choice(ITEMS_KO)
        g1 = pb.line(20, y, name, 9)
        g2 = pb.line(150, y, f"{price:,}", 9)
        bb = BoundingBox(x0=g1.bbox.x0, y0=min(g1.bbox.y0, g2.bbox.y0), x1=g2.bbox.x1,
                         y1=max(g1.bbox.y1, g2.bbox.y1))
        pb.blocks.append(GTBlock(id=f"item{i}", type=RegionType.KEY_VALUE, bbox=bb,
                                 text=f"{name} {price:,}", reading_order=pb.order,
                                 language="ko", lines=[g1, g2]))
        pb.order += 1
        y += 15
    y += 6
    pb.block("total", RegionType.KEY_VALUE, 20, y, 190, f"합계 {total:,}원", 11, bold=True,
             lang="ko")
    c.showPage()
    c.save()
    return buf.getvalue(), [pb.gt_page(0)], {"store": store, "total": f"{total:,}원"}


def _kind_multicolumn(rng: random.Random) -> tuple[bytes, list[GTPage], dict[str, str]]:
    c, buf = _new_canvas(A4)
    pb = PageBuilder(c, *A4)
    y0 = pb.block("title", RegionType.TITLE, 72, 60, 450, "Newsletter 소식지", 18, bold=True) + 14
    for col, x in enumerate((60.0, 315.0)):
        y = y0
        for i in range(3):
            lang = "ko" if (col + i) % 2 == 0 else "en"
            y = pb.block(f"c{col}p{i}", RegionType.PARAGRAPH, x, y, 220,
                         _text_for(lang, rng, 20), 10, lang=lang) + 10
    pb.page_number(1)
    c.showPage()
    c.save()
    return buf.getvalue(), [pb.gt_page(0)], {}


def _kind_hybrid(rng: random.Random) -> tuple[bytes, list[GTPage], dict[str, str]]:
    """Native text + an embedded image that contains text (needs OCR)."""
    # 1) render a text block to an image
    sub_pdf, sub_pages, _ = _kind_text("ko")(rng)
    img = _render_first_page(sub_pdf, 110)
    crop_h = int(img.height * 0.45)
    img = img.crop((0, 0, img.width, crop_h))
    sub_blocks = [b for b in sub_pages[0].blocks if b.bbox.y1 <= 0.45 and b.reading_order
                  is not None]
    c, buf = _new_canvas(A4)
    pb = PageBuilder(c, *A4)
    y = pb.block("title", RegionType.TITLE, 72, 60, 450, "Hybrid document 혼합형 문서", 16,
                 bold=True) + 10
    y = pb.block("para0", RegionType.PARAGRAPH, 72, y, 450, _text_for("en", rng, 18), 10,
                 lang="en") + 10
    ix, iw = 60.0, 475.0
    ih = iw * img.height / img.width
    b = io.BytesIO()
    img.save(b, format="PNG")
    b.seek(0)
    c.drawImage(ImageReader(b), ix, A4[1] - y - ih, width=iw, height=ih)
    # map sub-blocks (normalized in sub page) into the image area
    for sb in sub_blocks:
        def m(bx: BoundingBox) -> BoundingBox:
            return BoundingBox(
                x0=(ix + bx.x0 * iw) / A4[0], x1=(ix + bx.x1 * iw) / A4[0],
                y0=(y + bx.y0 / 0.45 * ih) / A4[1], y1=(y + bx.y1 / 0.45 * ih) / A4[1])
        pb.blocks.append(GTBlock(id=f"img_{sb.id}", type=sb.type, bbox=m(sb.bbox), text=sb.text,
                                 reading_order=pb.order, language="ko", in_image=True,
                                 lines=[GTLine(text=ln.text, bbox=m(ln.bbox)) for ln in sb.lines]))
        pb.order += 1
    c.showPage()
    c.save()
    return buf.getvalue(), [pb.gt_page(0)], {}


# ----------------------------------------------------------- raster variants


def _render_first_page(pdf: bytes, dpi: float) -> Image.Image:
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(pdf)
    try:
        img: Image.Image = doc[0].render(scale=dpi / 72).to_pil().convert("RGB")
        return img
    finally:
        doc.close()


def _noise(img: Image.Image, rng: random.Random, amount: float = 0.003) -> Image.Image:
    img = img.copy()
    px = img.load()
    if px is None:
        raise RuntimeError("cannot access pixels")
    n = int(img.width * img.height * amount)
    for _ in range(n):
        x, y = rng.randrange(img.width), rng.randrange(img.height)
        v = 0 if rng.random() < 0.5 else 255
        px[x, y] = (v, v, v)
    return img


def _rotate_box(b: BoundingBox, angle_deg: float, w: int, h: int) -> BoundingBox:
    """Transform a normalized box by PIL's rotate(angle, expand=False) (CCW, about center)."""
    a = math.radians(angle_deg)
    cx, cy = w / 2, h / 2
    pts = [(b.x0 * w, b.y0 * h), (b.x1 * w, b.y0 * h), (b.x0 * w, b.y1 * h), (b.x1 * w, b.y1 * h)]
    out = []
    for x, y in pts:
        dx, dy = x - cx, y - cy
        out.append((cx + dx * math.cos(a) + dy * math.sin(a),
                    cy - dx * math.sin(a) + dy * math.cos(a)))
    xs = [p[0] for p in out]
    ys = [p[1] for p in out]
    return BoundingBox.from_absolute(min(xs), min(ys), max(xs), max(ys), w, h)


def _rot90cw_box(b: BoundingBox) -> BoundingBox:
    return BoundingBox(x0=1 - b.y1, x1=1 - b.y0, y0=b.x0, y1=b.x1)


def _map_page(p: GTPage, fn: Callable[[BoundingBox], BoundingBox], swap: bool) -> GTPage:
    blocks = [b.model_copy(update={"bbox": fn(b.bbox), "lines": [
        ln.model_copy(update={"bbox": fn(ln.bbox)}) for ln in b.lines]}) for b in p.blocks]
    w, h = (p.height_pt, p.width_pt) if swap else (p.width_pt, p.height_pt)
    return p.model_copy(update={"blocks": blocks, "width_pt": w, "height_pt": h})


def _image_pdf(img: Image.Image, dpi: float) -> bytes:
    b = io.BytesIO()
    img.save(b, format="PDF", resolution=dpi, creationDate=FIXED_DATE.timetuple(),
             modDate=FIXED_DATE.timetuple())
    return b.getvalue()


def _rasterize(base: Callable[[random.Random], tuple[bytes, list[GTPage], dict[str, str]]],
               dpi: float, *, rotate90: bool = False, skew: float = 0.0, blur: float = 0.0,
               noise: float = 0.002) -> Callable[[random.Random],
                                                  tuple[bytes, list[GTPage], dict[str, str]]]:
    def make(rng: random.Random) -> tuple[bytes, list[GTPage], dict[str, str]]:
        pdf, pages, fields = base(rng)
        img = _render_first_page(pdf, dpi)
        page = pages[0]
        if skew:
            w, h = img.size
            img = img.rotate(skew, resample=Image.Resampling.BICUBIC, fillcolor=(255, 255, 255))
            page = _map_page(page, lambda b: _rotate_box(b, skew, w, h), swap=False)
        if rotate90:
            img = img.transpose(Image.Transpose.ROTATE_270)  # 90° clockwise
            page = _map_page(page, _rot90cw_box, swap=True)
        if blur:
            img = img.filter(ImageFilter.GaussianBlur(blur))
        if noise:
            img = _noise(img, rng, noise)
        return _image_pdf(img, dpi), [page], fields
    return make


KINDS: dict[str, tuple[Callable[[random.Random], tuple[bytes, list[GTPage], dict[str, str]]],
                       list[str]]] = {
    "ko_text": (_kind_text("ko"), ["ko"]),
    "en_text": (_kind_text("en"), ["en"]),
    "mixed_koen": (_kind_text("mixed"), ["ko", "en"]),
    "table_doc": (_kind_table, ["ko"]),
    "invoice": (_kind_invoice, ["ko"]),
    "receipt": (_kind_receipt, ["ko", "en"]),
    "multi_column": (_kind_multicolumn, ["ko", "en"]),
    "hybrid": (_kind_hybrid, ["ko", "en"]),
    "scanned": (_rasterize(_kind_text("ko"), 200), ["ko"]),
    "rotated_90": (_rasterize(_kind_text("en"), 200, rotate90=True), ["en"]),
    "skewed_3deg": (_rasterize(_kind_text("mixed"), 200, skew=3.0), ["ko", "en"]),
    "low_res": (_rasterize(_kind_text("ko"), 72, blur=0.6, noise=0.004), ["ko"]),
}


def generate(kind: str, seed: int, split: str) -> tuple[bytes, GTDocument]:
    fn, langs = KINDS[kind]
    rng = random.Random(f"{kind}:{seed}")
    pdf, pages, fields = fn(rng)
    gt = GTDocument(doc_id=f"{kind}-{seed:03d}", kind=kind, languages=langs, synthetic=True,
                    generator=GENERATOR, seed=seed, split=split,  # type: ignore[arg-type,unused-ignore]
                    pages=pages, fields=fields)
    return pdf, gt
