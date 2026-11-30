import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import pdf_fixtures as fx

from document_intelligence.evaluation.benchmark import run_benchmark, score_document
from document_intelligence.evaluation.datasets import (
    DatasetManifest,
    ManifestEntry,
    save_manifest,
    sha256_file,
    verify_files,
)
from document_intelligence.evaluation.groundtruth import GTBlock, GTDocument, GTPage
from document_intelligence.evaluation.report import regression_check, render_markdown
from document_intelligence.schemas.udr import BoundingBox, RegionType

REPO = Path(__file__).resolve().parents[2]
FONTS = REPO / "data" / "assets" / "fonts"


def _mini_dataset(tmp: Path) -> tuple[Path, Path]:
    data, mdir = tmp / "data", tmp / "manifests"
    data.mkdir()
    entries = []
    for name, maker, text in [
        ("native", lambda p: fx.native_pdf(p, ["Hello benchmark"], font="Helvetica"),
         "Hello benchmark"),
        ("scan", fx.scanned_pdf, "unreadable without OCR"),
    ]:
        pdf = maker(data / f"{name}.pdf")
        gt = GTDocument(doc_id=name, kind=name, languages=["en"], synthetic=True, split="eval",
                        pages=[GTPage(index=0, width_pt=595, height_pt=842, blocks=[GTBlock(
                            id="b0", type=RegionType.PARAGRAPH, text=text, reading_order=0,
                            bbox=BoundingBox(x0=0.1, y0=0.07, x1=0.4, y1=0.1))])])
        gtp = data / f"{name}.gt.json"
        gtp.write_text(gt.model_dump_json(), encoding="utf-8")
        entries.append(ManifestEntry(doc_id=name, file=pdf.name, sha256=sha256_file(pdf),
                                     gt_file=gtp.name, gt_sha256=sha256_file(gtp), kind=name,
                                     languages=["en"], split="eval"))
    m = DatasetManifest(name="mini", version="0", synthetic=True, description="test",
                        license="internal", license_status="internal", usage=["internal_eval"],
                        entries=entries)
    save_manifest(m, mdir)
    assert verify_files(m, data) == []
    return data, mdir


def test_benchmark_run_counts_failures_and_reports(tmp_path: Path) -> None:
    data, mdir = _mini_dataset(tmp_path)
    run = run_benchmark("mini", ["native"], split="eval", repeat=2, out_root=tmp_path / "runs",
                        data_dir=data, manifest_dir=mdir, cold_start=False, measure_vram=False)
    summ = json.loads((run / "summary.json").read_text(encoding="utf-8"))["systems"]["native"]
    by_kind = summ["text"]["by_kind"]
    assert by_kind["native"]["cer"] == 0.0
    assert by_kind["scan"]["cer"] == 1.0  # no OCR: full deletion, not excluded
    assert summ["text"]["overall"]["n_docs"] == 2
    assert "vision_pending" in summ["pending_components"]
    assert summ["performance"]["warm_latency_ms_per_doc"]["n"] == 4
    assert "layout" not in summ  # native does not declare layout: not scored
    md = render_markdown(run)
    assert "SYNTHETIC" in md and "native" in md
    docs = [json.loads(x) for x in (run / "docs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {d["doc_id"] for d in docs} == {"native", "scan"}


def test_regression_gate_detects_regressions(tmp_path: Path) -> None:
    data, mdir = _mini_dataset(tmp_path)
    base = run_benchmark("mini", ["native"], repeat=1, out_root=tmp_path / "runs", data_dir=data,
                         manifest_dir=mdir, cold_start=False, measure_vram=False)
    assert regression_check(base, base).passed
    head = tmp_path / "head"
    head.mkdir()
    s = json.loads((base / "summary.json").read_text(encoding="utf-8"))
    bad = copy.deepcopy(s)
    sysm = bad["systems"]["native"]
    sysm["text"]["overall"]["cer"] += 0.05
    sysm["performance"]["warm_latency_ms_per_doc"]["p95"] = max(
        50.0, sysm["performance"]["warm_latency_ms_per_doc"]["p95"] * 3)
    sysm["performance"]["peak_rss_mb"] *= 2
    (head / "summary.json").write_text(json.dumps(bad), encoding="utf-8")
    res = regression_check(base, head)
    assert not res.passed
    text = " ".join(res.problems)
    assert "text.cer regressed" in text and "latency" in text and "RSS" in text


def test_score_document_failure_is_full_deletion() -> None:
    gt = GTDocument(doc_id="d", kind="k", languages=["ko"], synthetic=True, split="eval",
                    pages=[GTPage(index=0, width_pt=1, height_pt=1, blocks=[GTBlock(
                        id="b", type=RegionType.PARAGRAPH, text="가나다", reading_order=0,
                        bbox=BoundingBox(x0=0, y0=0, x1=1, y1=1))])])
    m = score_document(gt, None, frozenset({"text", "reading_order"}), [], [])
    assert m["text"]["cer"] == 1.0 and m["text"]["cer_errors"] == 3
    assert m["reading_order"]["edit_score"] == 0.0


@pytest.mark.skipif(not (FONTS / "NanumGothic-Regular.ttf").is_file(),
                    reason="fonts not fetched (scripts/fetch_assets.py)")
def test_synthetic_generator_deterministic_and_gt_aligned(tmp_path: Path) -> None:
    import pypdfium2 as pdfium

    from document_intelligence.evaluation.synth.generator import generate, register_fonts

    register_fonts(FONTS)
    for kind in ("ko_text", "invoice", "rotated_90", "skewed_3deg", "multi_column", "hybrid"):
        pdf1, gt1 = generate(kind, 7, "eval")
        pdf2, gt2 = generate(kind, 7, "eval")
        assert pdf1 == pdf2 and gt1 == gt2, kind
        doc = pdfium.PdfDocument(pdf1)
        img = doc[0].render(scale=100 / 72).to_pil().convert("L")
        doc.close()
        w, h = img.size
        px = img.load()
        empty = 0
        lines = [ln for b in gt1.pages[0].blocks for ln in b.lines]
        for ln in lines:
            b = ln.bbox
            dark = sum(1 for y in range(int(b.y0 * h), min(h, int(b.y1 * h) + 1))
                       for x in range(int(b.x0 * w), min(w, int(b.x1 * w) + 1)) if px[x, y] < 128)
            empty += dark == 0
        assert lines and empty == 0, (kind, empty)
        assert (gt1.pages[0].width_pt > gt1.pages[0].height_pt) == (kind == "rotated_90")


def test_all_committed_manifests_are_valid() -> None:
    from document_intelligence.evaluation.datasets import MANIFEST_DIR, load_manifest

    names = [p.parent.name for p in MANIFEST_DIR.glob("*/manifest.json")]
    assert {"smoke", "kdoc_ocrbench_v2", "doclaynet_v12_test", "pubtabnet_val"} <= set(names)
    for n in names:
        m = load_manifest(n)
        assert m.license and m.usage
        if not m.synthetic:
            assert m.source_url, n
        assert "training" not in m.usage or m.license_status == "allowed", n
