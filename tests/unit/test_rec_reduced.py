"""EXP-007 (C): recognition output reduction. Decoding from per-frame summaries must equal
decoding from the full distribution (greedy-only path), and the derived ONNX graph must
compute those summaries."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

np = pytest.importorskip("numpy")

from document_intelligence.ocr.ctc import (  # noqa: E402
    DecodePolicy,
    ReducedFrames,
    decode_lines,
    decode_reduced_lines,
)


def _same(a: Any, b: Any) -> bool:
    return (a.indices == b.indices and a.char_frames == b.char_frames
            and a.char_probs == b.char_probs and a.char_max_probs == b.char_max_probs
            and a.log_prob == b.log_prob)


def _batch(seed: int, ties: bool) -> Any:
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(12, 30, 12)).astype(np.float32) * 3
    p = (np.exp(logits) / np.exp(logits).sum(axis=2, keepdims=True)).astype(np.float32)
    if ties:
        p[:, ::5, 4] = p[:, ::5, 11]  # exact char/space ties
        e = math.exp(2.0)
        p[:, 1::7, 6] = (p[:, 1::7, 11] * e).astype(np.float32)  # near ties after the bias
        p[:, 2::9, 0] = p[:, 2::9, 3]  # blank/char ties
    return p


@pytest.mark.parametrize("policy", [
    DecodePolicy(),
    DecodePolicy(space_bias_ko=2.0),
    DecodePolicy(space_bias_ko=2.0, space_bias_lat=-0.25),
    DecodePolicy(space_bias_ko=-1.0, space_bias_lat=1.0),
])
@pytest.mark.parametrize("ties", [False, True])
def test_reduced_decoding_equals_full(policy: DecodePolicy, ties: bool) -> None:
    p = _batch(7 if ties else 3, ties)
    hangul = {n: n % 2 == 0 for n in range(p.shape[0])}
    from document_intelligence.ocr.ctc import greedy_decode

    keys = {tuple(g.indices): n for n, g in enumerate(greedy_decode(p))}

    def is_h(idx: list[int]) -> bool:
        return hangul[keys[tuple(idx)]]

    full = decode_lines(p, policy, space=11, is_hangul=is_h)
    red = decode_reduced_lines(ReducedFrames.from_probs(p, 11), policy, space=11, is_hangul=is_h)
    assert full.biased_lines == red.biased_lines
    for a, b in zip(full.final, red.final, strict=True):
        assert _same(a, b)
    for a, b in zip(full.greedy, red.greedy, strict=True):
        assert _same(a, b)


def test_reduced_path_refuses_beam() -> None:
    p = _batch(1, False)
    with pytest.raises(ValueError, match="greedy"):
        decode_reduced_lines(ReducedFrames.from_probs(p, 11), DecodePolicy(mode="beam"),
                             space=11, is_hangul=lambda i: False)
    with pytest.raises(ValueError, match="greedy"):
        decode_reduced_lines(ReducedFrames.from_probs(p, 11),
                             DecodePolicy(mode="selective", sel_tau=0.9), space=11,
                             is_hangul=lambda i: False)


def test_derived_graph_computes_the_summaries(tmp_path: Path) -> None:
    """A tiny opset-7 'recogniser' (Softmax over the last axis) -> reduced graph -> the same
    summaries as the host reference, on the CPU EP."""
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper

    from document_intelligence.adapters.ocr.rec_reduced import build_reduced_model

    c = 12
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", "t", c])
    y = helper.make_tensor_value_info("fetch_name_0", TensorProto.FLOAT, ["n", "t", c])
    g = helper.make_graph([helper.make_node("Softmax", ["x"], ["fetch_name_0"], axis=2)],
                          "tiny", [x], [y])
    m = helper.make_model(g, opset_imports=[helper.make_operatorsetid("", 7)])
    m.ir_version = 7
    src = tmp_path / "tiny.onnx"
    onnx.save(m, str(src))
    dst = tmp_path / "tiny.reduced.onnx"
    rec = build_reduced_model(src, dst, space_index=c - 1)
    assert rec["source_sha256"] and rec["output_sha256"] and dst.is_file()
    rng = np.random.default_rng(0)
    logits = (rng.normal(size=(3, 20, c)) * 3).astype(np.float32)
    cpu = ["CPUExecutionProvider"]
    full = ort.InferenceSession(str(src), providers=cpu).run(None, {"x": logits})[0]
    outs = ort.InferenceSession(str(dst), providers=cpu).run(None, {"x": logits})
    names = [o["name"] for o in rec["outputs"]]
    got = dict(zip(names, outs, strict=True))
    ref = ReducedFrames.from_probs(full, c - 1)
    assert np.array_equal(got["top_idx"], ref.top_idx)
    assert np.array_equal(got["top_val"], ref.top_val)
    assert np.array_equal(got["alt_idx"], ref.alt_idx)
    assert np.array_equal(got["alt_val"], ref.alt_val)
    assert np.array_equal(got["p_space"], ref.p_space)
    assert got["row_sum"].dtype == np.float64
    assert np.allclose(got["row_sum"], ref.row_sum, rtol=0, atol=1e-12)


def test_bucket_width_rounds_up_and_respects_the_cap() -> None:
    from document_intelligence.ocr.preprocess import RecResizeSpec, bucket_width

    spec = RecResizeSpec()
    assert bucket_width(330, 0, spec) == 330  # off by default
    assert bucket_width(330, 64, spec) == 384
    assert bucket_width(384, 64, spec) == 384
    assert bucket_width(3190, 64, spec) == 3200  # capped at max_width
    assert bucket_width(3200, 64, spec) == 3200


def test_width_bucket_config_keeps_default_hash() -> None:
    from document_intelligence.pipeline.dococr import V02_FIELDS, DocOCRConfig

    assert V02_FIELDS["rec_width_bucket"] == 0 == DocOCRConfig().rec_width_bucket
