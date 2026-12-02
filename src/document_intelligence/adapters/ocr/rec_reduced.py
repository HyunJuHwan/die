"""EXP-007 (C): derived recogniser with reduced output (approval §8, "Recognition Output
Reduction").

The original PP-OCRv5 recogniser returns the full per-frame softmax ``[N, T, C]`` (C = 11,947):
for a batch of 6 lines of width 960 that is ~33 MB copied device -> host per batch, while the
greedy decoder needs only a few numbers per frame. The derived graph appends, on the device:

==============  ======================================  =====================================
output          meaning                                 ops (opset 7, like the source model)
==============  ======================================  =====================================
``top_idx``     argmax class (int64)                    ArgMax(axis 2)
``top_val``     its probability                         ReduceMax(axes [2])
``alt_idx``     best class other than the space         Add(-2 at the space) -> ArgMax
``alt_val``     its probability                         ReduceMax of the masked tensor
``p_space``     probability of the space                Slice + Squeeze
``row_sum``     sum over classes, float64               Cast(double) -> ReduceSum
==============  ======================================  =====================================

These are exactly the inputs of the space-biased greedy rule (``ocr.ctc.decode_reduced_lines``).
Only the **greedy-only fast path** may use this model: prefix / selective beam search, confidence
calibration and debug / numerical-parity paths need the full distribution and use the original
model (kept unchanged and hash-verified). The derived file and a JSON record (source and output
SHA-256, tool versions, added nodes) are written under ``models/derived/`` (git-ignored); the
licence of the source model applies unchanged (PP-OCRv5, Apache-2.0).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

OUTPUTS = ("top_idx", "top_val", "alt_idx", "alt_val", "p_space", "row_sum")
BUILDER_VERSION = "1"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_reduced_model(src: Path, dst: Path, *, space_index: int) -> dict[str, Any]:
    """Write the derived model to ``dst`` and its record to ``dst.with_suffix('.json')``."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(src))
    g = model.graph
    if len(g.output) != 1:
        raise ValueError("expected a recogniser with one output (per-frame softmax)")
    y = g.output[0].name
    dims = g.output[0].type.tensor_type.shape.dim
    n_cls = dims[-1].dim_value
    if not n_cls or not 0 <= space_index < n_cls:
        raise ValueError(f"bad class count {n_cls} / space index {space_index}")
    off = np.zeros(n_cls, dtype=np.float32)
    off[space_index] = -2.0  # probabilities are in [0, 1]: the space can never be the max
    nodes = [
        # a Constant node, not an initializer: the source model's IR version requires
        # initializers to be listed as graph inputs
        helper.make_node("Constant", [], ["rr_space_mask"],
                         value=numpy_helper.from_array(off, "rr_space_mask_value"),
                         name="rr_space_mask"),
        helper.make_node("ArgMax", [y], ["top_idx"], axis=2, keepdims=0, name="rr_top_idx"),
        helper.make_node("ReduceMax", [y], ["top_val"], axes=[2], keepdims=0, name="rr_top_val"),
        helper.make_node("Add", [y, "rr_space_mask"], ["rr_masked"], name="rr_mask"),
        helper.make_node("ArgMax", ["rr_masked"], ["alt_idx"], axis=2, keepdims=0,
                         name="rr_alt_idx"),
        helper.make_node("ReduceMax", ["rr_masked"], ["alt_val"], axes=[2], keepdims=0,
                         name="rr_alt_val"),
        helper.make_node("Slice", [y], ["rr_space3"], axes=[2], starts=[space_index],
                         ends=[space_index + 1], name="rr_space_slice"),
        helper.make_node("Squeeze", ["rr_space3"], ["p_space"], axes=[2], name="rr_space"),
        helper.make_node("Cast", [y], ["rr_y64"], to=TensorProto.DOUBLE, name="rr_cast64"),
        helper.make_node("ReduceSum", ["rr_y64"], ["row_sum"], axes=[2], keepdims=0,
                         name="rr_row_sum"),
    ]
    g.node.extend(nodes)
    nt = ["N", "T"]
    types = {"top_idx": TensorProto.INT64, "top_val": TensorProto.FLOAT,
             "alt_idx": TensorProto.INT64, "alt_val": TensorProto.FLOAT,
             "p_space": TensorProto.FLOAT, "row_sum": TensorProto.DOUBLE}
    del g.output[:]
    g.output.extend(helper.make_tensor_value_info(k, types[k], nt) for k in OUTPUTS)
    onnx.checker.check_model(model)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    record = {
        "kind": "derived ONNX: recogniser output reduction (EXP-007 C)",
        "builder": "document_intelligence.adapters.ocr.rec_reduced", "builder_version":
            BUILDER_VERSION, "onnx_version": onnx.__version__,
        "source": src.name, "source_sha256": _sha256(src), "output": dst.name,
        "output_sha256": _sha256(dst), "space_index": space_index, "classes": n_cls,
        "opset": [(o.domain, o.version) for o in model.opset_import],
        "added_nodes": [n.op_type for n in nodes], "removed_outputs": [y],
        "outputs": [{"name": k, "dtype": TensorProto.DataType.Name(types[k])} for k in OUTPUTS],
        "licence": "same as the source model (PP-OCRv5, Apache-2.0); attribution unchanged",
        "use": "greedy-only fast path; beam / calibration / debug use the original model",
    }
    dst.with_suffix(".json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return record


def reduced_model_for(src: Path, derived_dir: Path, *, space_index: int
                      ) -> tuple[Path, dict[str, Any]]:
    """Path of the derived model for ``src`` (built once per source hash and builder version;
    rebuilt if the file or its record does not match)."""
    src_sha = _sha256(src)
    dst = derived_dir / f"{src.stem}.reduced.v{BUILDER_VERSION}.{src_sha[:12]}.onnx"
    rec_p = dst.with_suffix(".json")
    if dst.is_file() and rec_p.is_file():
        rec: dict[str, Any] = json.loads(rec_p.read_text(encoding="utf-8"))
        if (rec.get("source_sha256") == src_sha and rec.get("space_index") == space_index
                and rec.get("output_sha256") == _sha256(dst)):
            return dst, rec
    return dst, build_reduced_model(src, dst, space_index=space_index)
