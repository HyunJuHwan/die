"""EXP-008: derived precision variants — records, hash checks, static variants never built on
the fly, KDoc never in the calibration set."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")


def _tiny(tmp: Path) -> Path:
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(0)
    w = numpy_helper.from_array((rng.normal(size=(4, 3, 3, 3)) * 0.2).astype(np.float32), "w")
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 3, 16, 16])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["n", 4, 16, 16])
    g = helper.make_graph([helper.make_node("Conv", ["x", "w"], ["c"], pads=[1, 1, 1, 1]),
                           helper.make_node("Relu", ["c"], ["y"])], "tiny", [x], [y],
                          initializer=[w])
    m = helper.make_model(g, opset_imports=[helper.make_operatorsetid("", 7)])
    m.ir_version = 7
    d = tmp / "tinymodel"
    d.mkdir()
    p = d / "inference.onnx"
    onnx.save(m, str(p))
    return p


@pytest.mark.parametrize("variant", ["fp16", "opset13", "int8_dyn"])
def test_variant_built_recorded_and_reused(tmp_path: Path, variant: str) -> None:
    from document_intelligence.adapters.ocr.model_variants import load_variant

    src = _tiny(tmp_path)
    before = src.read_bytes()
    p, rec = load_variant(src, tmp_path / "derived", variant)
    assert p.is_file() and rec["variant"] == variant and rec["source_sha256"]
    assert json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))["output_sha256"] \
        == rec["output_sha256"]
    assert src.read_bytes() == before  # the original is never modified
    p2, rec2 = load_variant(src, tmp_path / "derived", variant)  # reused, not rebuilt
    assert p2 == p and rec2 == rec
    x = np.random.default_rng(1).normal(size=(2, 3, 16, 16)).astype(np.float32)
    a = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    if variant == "fp16":
        return  # fp16 kernels are a CUDA path; numeric check in the build module
    b = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    tol = 1e-6 if variant == "opset13" else 0.1
    assert np.abs(a - b).max() < tol


def test_tampered_variant_is_rebuilt_and_static_is_never_built_on_the_fly(tmp_path: Path) -> None:
    from document_intelligence.adapters.ocr.model_variants import load_variant

    src = _tiny(tmp_path)
    p, rec = load_variant(src, tmp_path / "derived", "opset13")
    tampered = p.read_bytes() + b"x"
    p.write_bytes(tampered)
    p2, rec2 = load_variant(src, tmp_path / "derived", "opset13")  # hash mismatch -> rebuilt
    assert p2.read_bytes() != tampered and rec2["output_sha256"] == rec["output_sha256"]
    with pytest.raises(FileNotFoundError, match="calibration"):
        load_variant(src, tmp_path / "derived", "int8_qdq_minmax")
    with pytest.raises(ValueError):
        load_variant(src, tmp_path / "derived", "int4")


def test_calibration_never_uses_kdoc() -> None:
    from document_intelligence.evaluation.model_variants_build import CALIB_DATASETS

    assert not any(d.startswith("kdoc") for d in CALIB_DATASETS)
    assert set(CALIB_DATASETS) == {"doclaynet_en_v02", "smoke"}


def test_config_field_keeps_default_hash() -> None:
    from document_intelligence.pipeline.dococr import V02_FIELDS, DocOCRConfig

    assert V02_FIELDS["model_variant"] is None and DocOCRConfig().model_variant is None


def test_output_chain_to_softmax_finds_the_final_softmax() -> None:
    from onnx import TensorProto, helper

    from document_intelligence.adapters.ocr.model_variants import output_chain_to_softmax

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3, 4])
    shape = helper.make_tensor("s", TensorProto.INT64, [2], [6, 4])
    back = helper.make_tensor("b", TensorProto.INT64, [3], [2, 3, 4])
    nodes = [helper.make_node("Relu", ["x"], ["r"], name="relu"),
             helper.make_node("Reshape", ["r", "s"], ["f"], name="flat"),
             helper.make_node("Softmax", ["f"], ["sm"], name="sm", axis=1),
             helper.make_node("Reshape", ["sm", "b"], ["y"], name="unflat")]
    m = helper.make_model(helper.make_graph(nodes, "g", [x], [y], initializer=[shape, back]))
    assert output_chain_to_softmax(m) == ["unflat", "sm"]
    sig = helper.make_node("Sigmoid", ["r"], ["y"], name="sig")
    m2 = helper.make_model(helper.make_graph([nodes[0], sig], "g", [x], [y]))
    assert output_chain_to_softmax(m2) == []
