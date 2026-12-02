"""EXP-008: precision variants of the PP-OCRv5 ONNX models (derived files, approval §8).

* ``fp16``: ``onnxruntime.transformers.float16.convert_float_to_float16`` with
  ``keep_io_types=True`` (inputs / outputs stay float32), default op block list (recorded);
  intended for the CUDA EP.
* ``opset13``: ``onnx.version_converter`` to opset 13 (the source models are opset 7-era); the
  base for the INT8 variants (QuantizeLinear needs opset >= 10, per-channel >= 13). Its output
  is checked against the original before use (``tools/model_variants_build``).
* ``int8_dyn``: ``onnxruntime.quantization.quantize_dynamic`` (weights int8) on ``opset13``.
* ``int8_qdq_minmax`` / ``int8_qdq_pct``: ``quantize_static`` (QDQ, QInt8 weights / QUInt8
  activations) with MinMax or Percentile(99.99) calibration on ``opset13``. Calibration data:
  DocLayNet v0.2 Tuning + smoke Tuning pages only (owner decision 2026-12-01: KDoc is never used
  for calibration); built by ``evaluation/model_variants_build.py``, never on the fly.

The original FP32 files stay unchanged and are hash-verified at load (``verify_model_files``);
each derived file has a JSON record (source / output SHA-256, tool versions, every option). The
licence and attribution of the source model apply unchanged (PP-OCRv5, Apache-2.0).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

VARIANTS = ("fp16", "opset13", "int8_dyn", "int8_qdq_minmax", "int8_qdq_pct",
            "int8_qdq_minmax_fo", "int8_qdq_pct_fo")
STATIC = ("int8_qdq_minmax", "int8_qdq_pct", "int8_qdq_minmax_fo", "int8_qdq_pct_fo")
# v2 (registered b9dbe93): "_fo" = float output — the nodes from the graph output back to the
# final Softmax stay float, so a recogniser still returns a per-frame distribution
BUILDER_VERSION = "1"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def variant_path(src: Path, derived_dir: Path, variant: str, src_sha: str | None = None) -> Path:
    if variant not in VARIANTS:
        raise ValueError(f"unknown model variant {variant!r} (one of {VARIANTS})")
    sha = src_sha or _sha256(src)
    return derived_dir / f"{src.parent.name}.{variant}.v{BUILDER_VERSION}.{sha[:12]}.onnx"


def _versions() -> dict[str, str]:
    import onnx
    import onnxruntime

    return {"onnx": onnx.__version__, "onnxruntime": onnxruntime.__version__}


def _write_record(src: Path, dst: Path, variant: str, options: dict[str, Any],
                  extra: dict[str, Any] | None = None) -> dict[str, Any]:
    rec = {"kind": f"derived ONNX: {variant} (EXP-008)", "builder":
           "document_intelligence.adapters.ocr.model_variants", "builder_version": BUILDER_VERSION,
           **_versions(), "variant": variant, "source": f"{src.parent.name}/{src.name}",
           "source_sha256": _sha256(src), "output": dst.name, "output_sha256": _sha256(dst),
           "options": options, **(extra or {}),
           "licence": "same as the source model (PP-OCRv5, Apache-2.0); attribution unchanged"}
    dst.with_suffix(".json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    return rec


def build_fp16(src: Path, dst: Path) -> dict[str, Any]:
    import onnx
    from onnxruntime.transformers import float16

    opts = {"keep_io_types": True, "op_block_list": sorted(float16.DEFAULT_OP_BLOCK_LIST),
            "min_positive_val": 1e-7, "max_finite_val": 1e4, "disable_shape_infer": False}
    m = float16.convert_float_to_float16(
        onnx.load(str(src)), keep_io_types=True, min_positive_val=1e-7, max_finite_val=1e4)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(dst))
    return _write_record(src, dst, "fp16", opts)


def build_opset13(src: Path, dst: Path) -> dict[str, Any]:
    import onnx
    from onnx import version_converter

    m = version_converter.convert_version(onnx.load(str(src)), 13)
    onnx.checker.check_model(m)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(dst))
    return _write_record(src, dst, "opset13", {"target_opset": 13,
                                               "tool": "onnx.version_converter"})


def build_int8_dynamic(base13: Path, dst: Path, src: Path) -> dict[str, Any]:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    opts = {"weight_type": "QInt8", "per_channel": False, "reduce_range": False,
            "base": base13.name, "base_sha256": _sha256(base13)}
    quantize_dynamic(str(base13), str(dst), weight_type=QuantType.QInt8, per_channel=False,
                     reduce_range=False)
    return _write_record(src, dst, "int8_dyn", opts)


def output_chain_to_softmax(model: Any) -> list[str]:
    """Names of the nodes from the (single) graph output back to and including the last
    Softmax, through shape-only ops (Reshape / Transpose / Flatten / Squeeze / Unsqueeze).
    Empty if the output is not produced by such a chain (e.g. a detector)."""
    producer = {o: n for n in model.graph.node for o in n.output}
    chain: list[str] = []
    t = model.graph.output[0].name
    while t in producer:
        n = producer[t]
        chain.append(n.name)
        if n.op_type == "Softmax":
            return chain
        if n.op_type not in ("Reshape", "Transpose", "Flatten", "Squeeze", "Unsqueeze"):
            return []
        t = n.input[0]
    return []


def _named_copy(base13: Path, dst: Path) -> Path:
    """Copy of ``base13`` where every unnamed node gets a stable name (node exclusion works by
    name; the version converter leaves inserted nodes unnamed)."""
    import onnx

    m = onnx.load(str(base13))
    for i, n in enumerate(m.graph.node):
        if not n.name:
            n.name = f"dio_{i}_{n.op_type}"
    tmp = dst.with_name(dst.stem + ".named-input.onnx")
    onnx.save(m, str(tmp))
    return tmp


def build_int8_static(base13: Path, dst: Path, src: Path, variant: str,
                      batches: Callable[[], Any], calib_note: dict[str, Any]) -> dict[str, Any]:
    """``batches()`` yields input dicts ``{input_name: float32 array}`` (calibration data)."""
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    class Reader(CalibrationDataReader):  # type: ignore[misc]
        def __init__(self) -> None:
            self.it = iter(batches())

        def get_next(self) -> dict[str, Any] | None:
            return next(self.it, None)

    import onnx

    method = {"int8_qdq_minmax": CalibrationMethod.MinMax,
              "int8_qdq_pct": CalibrationMethod.Percentile}[variant.removesuffix("_fo")]
    qin, exclude = base13, []
    if variant.endswith("_fo"):
        qin = _named_copy(base13, dst)
        exclude = output_chain_to_softmax(onnx.load(str(qin)))
    # MinMax keeps only per-tensor min/max scalars (ReduceMin/ReduceMax outputs), so no memory
    # cap is needed. (ORT 1.32's CalibMaxIntermediateOutputs discards the collected batch
    # without computing ranges -> "No data is collected"; not used.) Percentile keeps the full
    # activations for its histograms, so the caller caps its det inputs (recorded).
    extra: dict[str, Any] = ({"CalibMovingAverage": False} if "minmax" in variant
                             else {"CalibPercentile": 99.99})
    opts = {"quant_format": "QDQ", "activation_type": "QUInt8", "weight_type": "QInt8",
            "per_channel": True, "calibrate_method": method.name, "extra_options": extra,
            "base": base13.name, "base_sha256": _sha256(base13),
            "nodes_to_exclude": exclude, "unnamed_nodes_named": qin != base13}
    try:
        quantize_static(str(qin), str(dst), Reader(), quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        per_channel=True, calibrate_method=method, extra_options=extra,
                        nodes_to_exclude=exclude)
    finally:
        if qin != base13:
            qin.unlink(missing_ok=True)
    return _write_record(src, dst, variant, opts, {"calibration": calib_note})


def load_variant(src: Path, derived_dir: Path, variant: str) -> tuple[Path, dict[str, Any]]:
    """Derived file for ``variant`` (built on demand for fp16 / opset13 / int8_dyn; the static
    INT8 variants must be pre-built with calibration data). The record must match the source
    hash and the file hash, otherwise the derived file is rebuilt (or refused for static)."""
    src_sha = _sha256(src)
    dst = variant_path(src, derived_dir, variant, src_sha)
    rec_p = dst.with_suffix(".json")
    if dst.is_file() and rec_p.is_file():
        rec: dict[str, Any] = json.loads(rec_p.read_text(encoding="utf-8"))
        if rec.get("source_sha256") == src_sha and rec.get("output_sha256") == _sha256(dst):
            return dst, rec
    if variant in STATIC:
        raise FileNotFoundError(f"{dst.name}: static INT8 variants are built with calibration "
                                "data by evaluation/model_variants_build.py")
    if variant == "fp16":
        return dst, build_fp16(src, dst)
    if variant == "opset13":
        return dst, build_opset13(src, dst)
    base13, _ = load_variant(src, derived_dir, "opset13")
    return dst, build_int8_dynamic(base13, dst, src)
