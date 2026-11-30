import sys
import time
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))

import pdf_fixtures as fx

from document_intelligence.adapters.native.image_reader import iter_images
from document_intelligence.adapters.native.pdfium_reader import analyze_pdf, open_pdf, render_page
from document_intelligence.core.ingest.guard import IngestLimits, InputTooLargeError
from document_intelligence.core.ingest.page_analyzer import PageFeatures, analyze_page
from document_intelligence.pipeline.native import parse_native
from document_intelligence.runtime.isolation import (
    IsolatedProcessError,
    IsolationTimeoutError,
    run_isolated,
)
from document_intelligence.schemas.udr import PdfKind, TextOrigin, TextSource


def test_native_korean_english_fast_path(tmp_path: Path) -> None:
    p = fx.native_pdf(tmp_path / "a.pdf", ["대한민국 정부 공문서", "Total amount 12,000원"])
    doc = parse_native(p, languages=["ko", "en"])
    page = doc.pages[0]
    assert page.analysis["route"] == "native_fast_path"
    assert page.text_source == TextSource.NATIVE
    assert doc.source.pdf_kind == PdfKind.NATIVE_TEXT
    texts = [s.text.raw for r in page.regions for s in r.spans]
    assert texts == ["대한민국 정부 공문서", "Total amount 12,000원"]
    span = page.regions[0].spans[0]
    assert span.origin == TextOrigin.NATIVE_LAYER
    # bbox: x=72pt of 595 -> ~0.121; first baseline at 770pt from bottom -> near top
    assert span.bbox is not None
    assert span.bbox.x0 == pytest.approx(72 / 595, abs=0.01)
    assert 0.05 < span.bbox.y0 < 0.1
    assert {s.script for s in page.scripts} == {"Hang", "Latn"}
    assert {lv.language for lv in doc.languages} == {"ko", "en"}
    steps = [s for s in doc.trace.steps if s.action == "route_page"]  # type: ignore[union-attr]
    assert steps[0].decision == "native_fast_path" and steps[0].reason
    assert steps[0].runtime is not None and steps[0].runtime.execution_provider == "cpu"


def test_two_columns_need_layout(tmp_path: Path) -> None:
    a = analyze_pdf(fx.two_column_pdf(tmp_path / "c.pdf"))[0]
    assert a.features.column_estimate == 2
    assert a.route == "native_plus_layout" and a.native_trusted


def test_table_lines_raise_complexity(tmp_path: Path) -> None:
    a = analyze_pdf(fx.table_pdf(tmp_path / "t.pdf"))[0]
    assert a.features.n_ruling_lines >= 6
    assert a.route == "native_plus_layout"


def test_scanned_and_ocr_layer_go_to_vision(tmp_path: Path) -> None:
    s = analyze_pdf(fx.scanned_pdf(tmp_path / "s.pdf"))[0]
    assert s.text_source == TextSource.IMAGE_ONLY and s.route == "vision"
    o = analyze_pdf(fx.ocr_layer_pdf(tmp_path / "o.pdf"))[0]
    assert o.text_source == TextSource.OCR_LAYER and o.route == "vision"
    assert not o.native_trusted
    doc = parse_native(tmp_path / "s.pdf")
    assert doc.source.pdf_kind == PdfKind.SCANNED
    assert doc.pages[0].regions == [] and "vision_pending" in doc.pages[0].analysis["pending"]
    skipped = [st for st in doc.trace.steps if st.action == "recognize"]  # type: ignore[union-attr]
    assert skipped and skipped[0].outcome == "skipped"


def test_hybrid_and_blank(tmp_path: Path) -> None:
    h = analyze_pdf(fx.hybrid_pdf(tmp_path / "h.pdf"))[0]
    assert h.text_source == TextSource.MIXED and h.route == "hybrid"
    b = analyze_pdf(fx.blank_pdf(tmp_path / "b.pdf"))[0]
    assert b.route == "empty"


def test_fragmented_glyphs_are_reassembled_into_lines(tmp_path: Path) -> None:
    doc = parse_native(fx.fragmented_pdf(tmp_path / "x.pdf"))
    lines = [s.text.raw for r in doc.pages[0].regions for s in r.spans]
    assert lines == ["Fragmented"] * 3
    assert doc.pages[0].analysis["native_trusted"]


def test_order_violations_reject_text_layer() -> None:
    f = PageFeatures(page_index=0, width_pt=595, height_pt=842, n_chars=100,
                     n_visible_chars=100, n_order_violations=30, n_order_pairs=90)
    a = analyze_page(f)
    assert not a.native_trusted and a.route == "vision"
    assert any("order" in r for r in a.reasons)


def test_unicode_errors_reject_text_layer() -> None:
    f = PageFeatures(page_index=0, width_pt=595, height_pt=842, n_chars=100,
                     n_visible_chars=100, n_unicode_errors=30, n_order_pairs=90)
    a = analyze_page(f)
    assert not a.native_trusted and a.route == "vision"
    assert any("unicode" in r for r in a.reasons)


def test_rotated_page_coordinates(tmp_path: Path) -> None:
    import pypdfium2 as pdfium

    p = fx.native_pdf(tmp_path / "r.pdf", ["Rotated page text"], font="Helvetica")
    pdf = pdfium.PdfDocument(str(p))
    pdf[0].set_rotation(90)
    rot = tmp_path / "r90.pdf"
    pdf.save(str(rot))
    pdf.close()
    doc = parse_native(rot)
    page = doc.pages[0]
    assert page.rotation == 90 and page.width_pt == pytest.approx(842)
    bb = page.regions[0].spans[0].bbox
    assert bb is not None
    # text runs top->bottom along the right side after 90° clockwise rotation
    assert bb.height > bb.width and bb.x0 > 0.85


def test_page_limit(tmp_path: Path) -> None:
    p = fx.native_pdf(tmp_path / "a.pdf", ["x"])
    with pytest.raises(InputTooLargeError), open_pdf(p, IngestLimits(max_pages=0)):
        pass


def test_render_respects_pixel_limit(tmp_path: Path) -> None:
    p = fx.native_pdf(tmp_path / "a.pdf", ["x"])
    with open_pdf(p) as pdf:
        img, dpi = render_page(pdf[0], 300, IngestLimits(max_image_pixels=1_000_000))
    assert img.width * img.height <= 1_000_000 * 1.01 and dpi < 300


def test_image_loader_dpi_exif_tiff_and_bomb(tmp_path: Path) -> None:
    png = tmp_path / "a.png"
    Image.new("RGB", (200, 100), "white").save(png, dpi=(300, 300))
    li = next(iter_images(png))
    assert li.dpi == pytest.approx(300, abs=1) and not li.dpi_assumed
    assert li.width_pt == pytest.approx(48, abs=0.5)
    jpg = tmp_path / "b.jpg"
    im = Image.new("RGB", (200, 100), "white")
    exif = im.getexif()
    exif[0x0112] = 6  # rotate 90 CW on display
    im.save(jpg, exif=exif)
    lj = next(iter_images(jpg))
    assert lj.exif_rotated and (lj.width_px, lj.height_px) == (100, 200)
    nodpi = tmp_path / "n.png"
    Image.new("RGB", (10, 10)).save(nodpi)
    assert next(iter_images(nodpi)).dpi_assumed
    tif = tmp_path / "m.tif"
    frames = [Image.new("RGB", (50, 50), c) for c in ("white", "black", "red")]
    frames[0].save(tif, save_all=True, append_images=frames[1:])
    assert len(list(iter_images(tif))) == 3
    with pytest.raises(InputTooLargeError):
        list(iter_images(png, IngestLimits(max_image_pixels=10_000)))
    with pytest.raises(InputTooLargeError):
        list(iter_images(tif, IngestLimits(max_pages=2)))


def test_isolation_timeout_and_error(tmp_path: Path) -> None:
    with pytest.raises(IsolationTimeoutError):
        run_isolated(time.sleep, 30, timeout=3)
    with pytest.raises(IsolatedProcessError):
        run_isolated(int, "not-a-number", timeout=60)
    p = fx.native_pdf(tmp_path / "a.pdf", ["isolated parse"], font="Helvetica")
    doc = run_isolated(parse_native, str(p), timeout=120)
    assert doc.pages[0].regions[0].text == "isolated parse"
