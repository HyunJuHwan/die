"""Stage B building blocks: recognition crop policy (EXP-003), decoding policy with selective
beam and space bias (EXP-004), config plumbing. No model needed."""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from document_intelligence.ocr.crop_policy import (  # noqa: E402
    CropPolicy,
    official_crop_quad,
    pad_quad,
    round_quad,
)
from document_intelligence.ocr.ctc import (  # noqa: E402
    DecodePolicy,
    apply_space_bias,
    decode_lines,
    greedy_decode,
    space_near_tie,
)

Q = np.array([[10.4, 20.6], [110.5, 20.2], [110.7, 40.5], [10.2, 40.9]])


def test_default_policy_is_identity() -> None:
    p = CropPolicy()
    assert p.is_default
    assert np.array_equal(p.apply(Q, 200, 100), Q)
    assert CropPolicy.from_any(None) == p
    assert CropPolicy.from_any({"pad_y_px": 2}) == CropPolicy(pad_y_px=2)


def test_pad_quad_axis_aligned() -> None:
    r = np.array([[10.0, 20.0], [110.0, 20.0], [110.0, 40.0], [10.0, 40.0]])
    out = pad_quad(r, 2.0, 1.0)
    assert out.tolist() == [[8, 19], [112, 19], [112, 41], [8, 41]]
    assert pad_quad(r, -1.0, 0.0).tolist() == [[11, 20], [109, 20], [109, 40], [11, 40]]


def test_relative_padding_uses_text_height() -> None:
    r = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 20.0], [0.0, 20.0]])
    out = CropPolicy(pad_y_rel=0.1).apply(r, 200, 100)  # 0.1 * 20 px = 2 px vertically
    assert out[:, 1].tolist() == [-2, -2, 22, 22] and out[:, 0].tolist() == [0, 100, 100, 0]


def test_relative_padding_tall_box_uses_short_side() -> None:
    # a vertical-text line: 20 px wide, 300 px tall -> glyph height is 20 px, not 300 px
    tall = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 300.0], [0.0, 300.0]])
    out = CropPolicy(pad_x_rel=0.1).apply(tall, 100, 400)
    assert out[:, 0].tolist() == [-2, 22, 22, -2]  # 0.1 * 20, not 0.1 * 300


def test_rounding_modes() -> None:
    assert round_quad(Q, "floor", 200, 100).tolist()[0] == [10, 20]
    assert round_quad(Q, "ceil", 200, 100).tolist()[0] == [11, 21]
    out = round_quad(Q, "outward", 200, 100)  # TL goes up-left, BR goes down-right
    assert out[0].tolist() == [10, 20] and out[2].tolist() == [111, 41]
    with pytest.raises(ValueError):
        round_quad(Q, "bogus", 200, 100)


def test_official_crop_quad_rectangle_and_clip() -> None:
    r = np.array([[10.2, 20.4], [110.6, 20.4], [110.6, 40.4], [10.2, 40.4]])
    o = official_crop_quad(r, 200, 100)
    assert o.shape == (4, 2)
    assert {tuple(map(float, p)) for p in o} == {(10, 20), (111, 20), (111, 40), (10, 40)}
    neg = np.array([[-5.0, -3.0], [50.0, -3.0], [50.0, 10.0], [-5.0, 10.0]])
    assert official_crop_quad(neg, 200, 100).min() > -1e-6  # clipped (boxPoints float noise)


def _probs(rows: list[list[float]]) -> np.ndarray:
    a = np.asarray(rows, dtype=np.float32)
    return a / a.sum(axis=1, keepdims=True)


# classes: 0 blank, 1 'a', 2 '가', 3 ' ' (space, last)
P_TIE = _probs([[0.05, 0.9, 0.0, 0.05], [0.4, 0.05, 0.0, 0.55], [0.05, 0.9, 0.0, 0.05]])


def test_space_bias_renormalises_and_zero_is_noop() -> None:
    b = apply_space_bias(P_TIE, 3, 1.0)
    assert np.allclose(b.sum(axis=1), 1.0)
    assert b[1, 3] > P_TIE[1, 3]
    assert np.allclose(apply_space_bias(P_TIE, 3, 0.0), P_TIE)
    # odds ratio of space vs the rest scales by e^beta
    r0 = P_TIE[1, 3] / (1 - P_TIE[1, 3])
    r1 = b[1, 3] / (1 - b[1, 3])
    assert r1 / r0 == pytest.approx(math.e, rel=1e-5)


def test_default_decode_policy_equals_greedy() -> None:
    res = decode_lines(P_TIE[None], DecodePolicy(), space=3, is_hangul=lambda i: False)
    g = greedy_decode(P_TIE[None])
    assert res.final[0].indices == g[0].indices and res.beam_lines == 0
    assert res.greedy[0].indices == g[0].indices


def test_negative_space_bias_removes_a_weak_space_latin_only() -> None:
    assert greedy_decode(P_TIE[None])[0].indices == [1, 3, 1]  # "a a"
    pol = DecodePolicy(space_bias_lat=-1.0)
    res = decode_lines(P_TIE[None], pol, space=3, is_hangul=lambda i: False)
    assert res.final[0].indices == [1, 1] and res.biased_lines == 1  # "aa" (blank between)
    assert res.greedy[0].indices == [1, 3, 1]  # raw greedy kept
    # the Korean bias is not applied to a line without Hangul
    res2 = decode_lines(P_TIE[None], DecodePolicy(space_bias_ko=-1.0), space=3,
                        is_hangul=lambda i: False)
    assert res2.final[0].indices == [1, 3, 1] and res2.biased_lines == 0


# frame 1: space 0.45 vs best non-blank character 'a' 0.40 (blank 0.15): a space/character
# near-tie with gap 0.05. (P_TIE's middle frame is a blank/space pair, which since review D8-4
# no longer counts as a near-tie: see test_stage_b_review_fixes.test_near_tie_ignores_blank.)
P_NEAR = _probs([[0.05, 0.9, 0.0, 0.05], [0.15, 0.40, 0.0, 0.45], [0.05, 0.9, 0.0, 0.05]])


def test_selective_beam_triggers_on_near_tie_only() -> None:
    assert space_near_tie(P_NEAR, 3, 0.1)
    assert not space_near_tie(P_NEAR, 3, 0.04)
    assert not space_near_tie(P_TIE, 3, 0.2)  # blank/space pair only
    pol = DecodePolicy(mode="selective", sel_margin=0.1)
    res = decode_lines(np.stack([P_NEAR, P_NEAR]), pol, space=3, is_hangul=lambda i: False)
    assert res.beam_lines == 2
    calm = _probs([[0.05, 0.9, 0.0, 0.05]] * 3)
    res = decode_lines(calm[None], pol, space=3, is_hangul=lambda i: False)
    assert res.beam_lines == 0
    res = decode_lines(calm[None], DecodePolicy(mode="selective", sel_tau=0.95), space=3,
                       is_hangul=lambda i: False)
    assert res.beam_lines == 1  # min char prob 0.9 < tau


def test_config_accepts_json_dicts_and_keeps_default_hash_fields() -> None:
    from document_intelligence.ocr.detection import DBParams
    from document_intelligence.pipeline.dococr import V02_FIELDS, DocOCRConfig

    c = DocOCRConfig(db={"thresh": 0.2}, crop_policy={"pad_y_px": 2.0})  # type: ignore[arg-type]
    assert isinstance(c.db, DBParams) and c.db.thresh == 0.2
    assert isinstance(c.crop_policy, CropPolicy) and c.crop_policy.pad_y_px == 2.0
    pol = DocOCRConfig(decoder="selective", sel_tau=0.7, space_bias_ko=0.5).decode_policy()
    assert pol == DecodePolicy(mode="selective", sel_tau=0.7, space_bias_ko=0.5)
    # v0.2-B default (ADR-0014): only the Korean space bias differs from v0.1
    d = DocOCRConfig()
    assert (d.space_bias_ko, d.space_bias_lat, d.decoder) == (2.0, 0.0, "greedy")
    assert [k for k, v in V02_FIELDS.items() if getattr(d, k) != v] == ["space_bias_ko"]
    v01 = DocOCRConfig(space_bias_ko=0.0)
    assert all(getattr(v01, k) == v for k, v in V02_FIELDS.items())


@pytest.mark.parametrize("beta", [-2.0, -1.0, -0.25, 0.25, 1.0, 2.0])
def test_biased_greedy_line_equals_materialised_bias(beta: float) -> None:
    """The fast path must give exactly the labels (and the same probabilities up to float32
    rounding) as decoding the explicitly biased and renormalised matrix."""
    from document_intelligence.ocr.ctc import biased_greedy_line

    rng = np.random.default_rng(abs(int(beta * 100)) + 7)
    for _ in range(50):
        logits = rng.normal(size=(30, 12)).astype(np.float32) * 3
        p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        fast = biased_greedy_line(p.astype(np.float32), 11, beta)
        ref = greedy_decode(apply_space_bias(p.astype(np.float32), 11, beta)[None])[0]
        assert fast.indices == ref.indices and fast.char_frames == ref.char_frames
        assert np.allclose(fast.char_probs, ref.char_probs, atol=1e-6)
