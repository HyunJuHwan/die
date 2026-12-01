"""Real-model integration tests for DocOCR (need downloaded weights; ML env).

Run:  .venv-ml\\Scripts\\python -m pytest -m "model or gpu" tests/unit/test_dococr_models.py
They are deselected by default (pyproject addopts) because weights are not in git.
"""

from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
pytest.importorskip("onnxruntime")

REPO = Path(__file__).resolve().parents[2]
FONT = REPO / "data" / "assets" / "fonts" / "NanumGothic-Regular.ttf"
MODELS = REPO / "models"


def _need_models() -> None:
    for mid in ("ppocr.v5.mobile_det", "ppocr.v5.korean_mobile_rec", "ppocr.v5.en_mobile_rec"):
        if not (MODELS / mid / "inference.onnx").is_file():
            pytest.skip(f"model {mid} not fetched")
    if not FONT.is_file():
        pytest.skip("font asset not fetched")


def _page(lines: list[str], size: int = 34) -> "np.ndarray":
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (1400, 120 + 80 * len(lines)), "white")
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(str(FONT), size)
    for i, t in enumerate(lines):
        d.text((60, 60 + 80 * i), t, fill="black", font=f)
    return np.asarray(img)


LINES = ["업무 처리 결과 보고서", "Quarterly Service Report 2026", "예산 집행 현황 및 계획"]


@pytest.mark.model
def test_cpu_reads_korean_and_english() -> None:
    _need_models()
    from document_intelligence.pipeline.dococr import DocOCRConfig, DocOCREngine

    eng = DocOCREngine(DocOCRConfig(device="cpu"))
    res = eng.ocr_image(_page(LINES))
    assert [ln.text for ln in res.lines] == LINES
    assert eng.runtimes["det"].execution_provider == "CPUExecutionProvider"  # type: ignore[union-attr]
    for k in ("det_preprocess", "det_infer", "det_postprocess", "crop", "rec_infer", "total"):
        assert res.timings_ms[k] >= 0
    # Lines are sorted top-to-bottom and boxes are inside the page.
    ys = [ln.bbox[1] for ln in res.lines]
    assert ys == sorted(ys)
    assert all(0 <= ln.bbox[0] < ln.bbox[2] <= res.width for ln in res.lines)


@pytest.mark.model
def test_english_recognizer_adapter() -> None:
    _need_models()
    from document_intelligence.pipeline.dococr import REC_MODELS, DocOCRConfig, DocOCREngine

    eng = DocOCREngine(DocOCRConfig(device="cpu", rec_model_id=REC_MODELS["en"]))
    res = eng.ocr_image(_page(["Invoice number 4471", "Total amount due"]))
    assert [ln.text for ln in res.lines] == ["Invoice number 4471", "Total amount due"]
    assert eng.recognizer.info is not None and eng.recognizer.info.num_classes == 438


@pytest.mark.model
def test_recognizer_inspection_detects_ctc_and_charset() -> None:
    _need_models()
    from document_intelligence.adapters.ocr.ppocr_onnx import PPOCRRecognizer

    rec = PPOCRRecognizer(device="cpu")
    rec.load()
    info = rec.info
    assert info is not None
    assert info.decoder == "ctc" and info.num_classes == 11947
    assert info.probs_are_normalized and info.time_stride == 8
    assert info.charset_stats["hangul_syllables"] == 11172


@pytest.mark.model
def test_udr_document_from_ocr() -> None:
    _need_models()
    from document_intelligence.pipeline.dococr import DocOCRConfig, DocOCREngine, build_document

    eng = DocOCREngine(DocOCRConfig(device="cpu"))
    res = eng.ocr_image(_page(LINES[:1]))
    doc = build_document([res], sha256="0" * 64, media_type="image/png", size_bytes=1,
                         page_sizes_pt=[(1400 * 0.36, 200 * 0.36)], engine=eng)
    (r,) = doc.pages[0].regions
    assert r.spans[0].text.normalized == LINES[0]
    assert r.bbox.polygon is not None and len(r.bbox.polygon) == 4
    assert r.provenance.model_id == "ppocr.v5.korean_mobile_rec"
    assert doc.trace is not None and "det_infer" in doc.trace.steps[0].details["timings_ms"]


@pytest.mark.model
def test_license_gate_blocks_product_profile() -> None:
    _need_models()
    from document_intelligence.core.interfaces import LicenseGateError
    from document_intelligence.pipeline.dococr import DocOCRConfig, DocOCREngine

    eng = DocOCREngine(DocOCRConfig(device="cpu", deployment_profile="product"))
    with pytest.raises(LicenseGateError):
        eng.load()  # PP-OCR ONNX cards are `partial` until decision A1


@pytest.mark.gpu
@pytest.mark.model
def test_cuda_ep_is_really_used_and_matches_cpu_text() -> None:
    _need_models()
    import onnxruntime as ort

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        pytest.skip("CUDA EP not available")
    from document_intelligence.pipeline.dococr import DocOCRConfig, DocOCREngine

    gpu = DocOCREngine(DocOCRConfig(device="cuda"))
    res = gpu.ocr_image(_page(LINES))
    for rt in gpu.runtimes.values():
        assert rt is not None and rt.execution_provider == "CUDAExecutionProvider"
        assert not rt.fallback
    assert [ln.text for ln in res.lines] == LINES


@pytest.mark.model
def test_describe_has_every_baseline_item_and_stable_config_hash() -> None:
    """A-1: describe() carries the 15 baseline items (model/dictionary hashes, precision,
    full config + hash, pre/post-processing); the config hash changes with the config."""
    _need_models()
    from document_intelligence.evaluation.baseline_meta import REQUIRED_DOCOCR
    from document_intelligence.pipeline.dococr import DocOCRConfig, DocOCREngine

    a = DocOCREngine(DocOCRConfig(device="cpu"))
    a.load()
    da = a.describe()
    for k in REQUIRED_DOCOCR:
        assert da.get(k) not in (None, {}, ""), k
    assert da["precision"] == "fp32"
    assert len(da["dictionary"]["sha256"]) == 64 and da["dictionary"]["classes"] > 11000
    assert set(da["model_files"]) == {"ppocr.v5.mobile_det/inference.onnx",
                                      "ppocr.v5.mobile_det/inference.yml",
                                      "ppocr.v5.korean_mobile_rec/inference.onnx",
                                      "ppocr.v5.korean_mobile_rec/inference.yml"}
    assert "softmax" in da["rec_output"]
    b = DocOCREngine(DocOCRConfig(device="cpu"))
    b.load()
    assert b.describe()["config_sha256"] == da["config_sha256"]
    c = DocOCREngine(DocOCRConfig(device="cpu", decoder="beam"))
    c.load()
    assert c.describe()["config_sha256"] != da["config_sha256"]
