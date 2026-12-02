"""Stage B independent review (D8) round 1: reproduction tests written before the fixes.

1. the fast space-biased greedy path must give exactly (labels *and* float32 probabilities) the
   specification below, including exact ties;
2. the beta_lat selection cohort must be the registered one (DocLayNet v0.2 tuning + smoke en);
3. Hangul detection must cover conjoining / compatibility jamo, and the stored raw greedy text
   must not be normalised;
4. the selective-beam near-tie trigger must compare the space with the best non-blank class.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest

np = pytest.importorskip("numpy")

from document_intelligence.ocr.ctc import (  # noqa: E402
    _path_hypothesis,
    biased_greedy_line,
    space_near_tie,
)


def spec_biased_greedy(p: Any, space: int, beta: float, blank: int = 0) -> Any:
    """Specification of the space-biased greedy path (R-013 §5).

    Labels: argmax over the *unnormalised* weights ``p_c · w_c`` (``w_space = e^β``, else 1) in
    float64, lowest index on exact ties (numpy convention). The per-frame normaliser is a common
    positive factor, so it cannot change the order; rounding the normalised matrix to float32
    before the argmax (the first implementation) creates ties that the defined distribution does
    not have. Probabilities: ``float32(p_label · w_label / Z_t)`` with
    ``Z_t = Σ_c p_c (float64 accumulation) + p_space (e^β − 1)``."""
    e = math.exp(beta)
    w = p.astype(np.float64)
    w[:, space] *= e
    lab = w.argmax(axis=1)
    z = p.sum(axis=1, dtype=np.float64) + p[:, space].astype(np.float64) * (e - 1.0)
    prob = (w[np.arange(len(lab)), lab] / z).astype(np.float32)
    return _path_hypothesis(lab, prob, blank)


def _same(a: Any, b: Any) -> bool:
    return (a.indices == b.indices and a.char_frames == b.char_frames
            and a.char_probs == b.char_probs and a.char_max_probs == b.char_max_probs
            and a.log_prob == b.log_prob)


def test_negative_beta_exact_tie_goes_to_lower_index() -> None:
    beta = math.log(0.5)
    if math.exp(beta) != 0.5:  # pragma: no cover - platform libm
        pytest.skip("exp(log(0.5)) is not exactly 0.5 here")
    # classes: 0 blank, 1 'a', 2 space (last). Frame 1: space 0.6 best, 'a' 0.3 -> after the
    # bias the space weight 0.6 * 0.5 equals 'a' 0.3 exactly (float32 scaling by 2 is exact):
    # tie -> lowest index ('a') wins; the space must not survive the tie.
    p = np.array([[0.1, 0.8, 0.1], [0.1, 0.3, 0.6], [0.1, 0.8, 0.1]], dtype=np.float32)
    assert float(p[1, 2]) * 0.5 == float(p[1, 1])
    want = spec_biased_greedy(p, 2, beta)
    assert want.indices == [1]  # 'a' run over frames 0-2 collapses to one 'a'
    assert _same(biased_greedy_line(p, 2, beta), want)


def test_positive_beta_exact_tie_keeps_lower_index() -> None:
    beta = math.log(2.0)
    if math.exp(beta) != 2.0:  # pragma: no cover
        pytest.skip("exp(log(2)) is not exactly 2 here")
    p = np.array([[0.25, 0.5, 0.25]], dtype=np.float32)  # space 0.25*2 == 'a' 0.5
    assert _same(biased_greedy_line(p, 2, beta), spec_biased_greedy(p, 2, beta))


@pytest.mark.parametrize("beta", [-2.0, -1.0, -0.25, 0.25, 1.0, 2.0])
def test_fast_path_is_bit_identical_to_spec(beta: float) -> None:
    rng = np.random.default_rng(abs(int(beta * 100)) + 11)
    e = math.exp(beta)
    for k in range(60):
        logits = rng.normal(size=(30, 12)).astype(np.float32) * 3
        p = (np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)).astype(np.float32)
        if k % 3 == 0:  # near-ties after the bias: put a class at float32(p_space * e^beta)
            rows = rng.choice(30, size=10, replace=False)
            for r in rows:
                c = int(rng.integers(1, 11))
                p[r, c] = np.float32(p[r, 11] * e)
        if k % 3 == 1:  # exact float32 ties between classes (incl. blank) in the raw output
            p[::4, 3] = p[::4, 5]
        got = biased_greedy_line(p, 11, beta)
        assert _same(got, spec_biased_greedy(p, 11, beta)), (beta, k)


# -- 4. near-tie trigger -----------------------------------------------------------------


def test_near_tie_ignores_blank() -> None:
    # classes 0 blank, 1 'a', 2 space. Frame: blank 0.50, space 0.45, 'a' 0.05.
    # The two best classes are blank and space (gap 0.05) but the best non-blank, non-space
    # class ('a', 0.05) is 0.40 away from the space -> not a space/character near-tie.
    p = np.array([[0.50, 0.05, 0.45]], dtype=np.float32)
    assert not space_near_tie(p, 2, 0.1)
    # a real space/character tie
    q = np.array([[0.10, 0.48, 0.42]], dtype=np.float32)
    assert space_near_tie(q, 2, 0.1)
    assert not space_near_tie(q, 2, 0.05)


# -- 3. Hangul detection and raw text ---------------------------------------------------------


def test_hangul_detection_covers_jamo() -> None:
    from document_intelligence.ocr.charset import contains_hangul

    assert contains_hangul("가")
    assert contains_hangul("가")  # conjoining jamo (choseong + jungseong)
    assert contains_hangul("ㄱ")  # compatibility jamo U+3131
    assert contains_hangul("ꥠ") and contains_hangul("ힰ") and contains_hangul("ﾡ")
    assert not contains_hangul("abc 123 ·")


def test_recogniser_uses_shared_hangul_rule() -> None:
    from document_intelligence.adapters.ocr.ppocr_onnx import line_is_hangul

    tokens = ["", "a", "ᄀ", "ㄱ", "가", " "]
    assert line_is_hangul(tokens, [2]) and line_is_hangul(tokens, [3])
    assert line_is_hangul(tokens, [1, 4]) and not line_is_hangul(tokens, [1, 5])


def test_bench_keeps_raw_greedy_and_raw_final_text(monkeypatch: pytest.MonkeyPatch) -> None:
    from document_intelligence.evaluation import ocr_bench
    from document_intelligence.ocr.postprocess import OCRLine

    raw_final = "  가나　다  "
    raw_greedy = "가나다가 "
    line = OCRLine(quad=np.zeros((4, 2)), text_raw=raw_final, text="가나 다",
                   det_score=1.0, rec_score=0.9, text_greedy=raw_greedy)
    engine = SimpleNamespace(ocr_image=lambda img: SimpleNamespace(lines=[line],
                                                                   timings_ms={"x": 1.0}))
    system = object.__new__(ocr_bench.DocOCRSystem)
    system.engine = engine  # type: ignore[attr-defined]
    monkeypatch.setattr(ocr_bench, "_load_rgb", lambda s: None)
    out = system.run_pages([SimpleNamespace(id="p1")], repeat=1)  # type: ignore[list-item]
    ln = out["p1"].lines[0]
    assert ln.text == "가나 다"  # evaluation text unchanged
    assert ln.text_greedy == raw_greedy  # raw greedy kept byte-for-byte
    assert ln.text_raw == raw_final


# -- 2. beta selection cohorts ------------------------------------------------------------------


def _row(ds: str, lang: str, gt: str) -> dict[str, Any]:
    return {"dataset": ds, "language": lang, "gt": gt, "ws_tp": 1, "ws_fp": 0, "ws_fn": 0,
            "ed": 0, "ref": 1, "exact": 1, "greedy_exact": 1}


def test_beta_selection_cohorts_follow_registration() -> None:
    from document_intelligence.evaluation.space_bias_select import cohort

    rows = [_row("doclaynet_en_v02", "en", "Total 12"),
            _row("smoke", "en", "Invoice no. 7"),
            _row("smoke", "ko", "2026-12-01"),  # ko document line without Hangul
            _row("smoke", "mixed", "ABC Corp."),  # mixed document line without Hangul
            _row("smoke", "ko", "합계 금액"),
            _row("smoke", "mixed", "ABC 주식회사"),
            _row("kdoc_ko_v02", "ko", "보고서"),  # never part of any selection cohort
            _row("doclaynet_en", "en", "legacy")]  # legacy is not tuning data
    lat = cohort(rows, "lat")
    ko = cohort(rows, "ko")
    assert [r["gt"] for r in lat] == ["Total 12", "Invoice no. 7"]
    assert [r["gt"] for r in ko] == ["합계 금액", "ABC 주식회사"]


# -- owner decision 2026-12-02: V2' = beta_ko +2.0, beta_lat 0 ------------------------------


def test_v2_prime_latin_lines_equal_greedy_and_hangul_lines_equal_v2() -> None:
    from document_intelligence.ocr.ctc import DecodePolicy, decode_lines, greedy_decode

    rng = np.random.default_rng(20261202)
    logits = rng.normal(size=(40, 25, 12)).astype(np.float32) * 3
    p = (np.exp(logits) / np.exp(logits).sum(axis=2, keepdims=True)).astype(np.float32)
    hangul_lines = set(range(0, 40, 3))
    is_h = {n: n in hangul_lines for n in range(40)}
    greedy = greedy_decode(p)
    key = {tuple(g.indices): n for n, g in enumerate(greedy)}

    def is_hangul(idx: list[int]) -> bool:
        return is_h[key[tuple(idx)]]

    v2 = decode_lines(p, DecodePolicy(space_bias_ko=2.0, space_bias_lat=-0.25), space=11,
                      is_hangul=is_hangul)
    v2p = decode_lines(p, DecodePolicy(space_bias_ko=2.0, space_bias_lat=0.0), space=11,
                       is_hangul=is_hangul)
    assert len(key) == 40  # distinct greedy paths -> the script lookup is unambiguous
    for n in range(40):
        if n in hangul_lines:
            assert _same(v2p.final[n], v2.final[n])
        else:
            assert v2p.final[n] is greedy[n] or _same(v2p.final[n], greedy[n])
    assert v2p.biased_lines == len(hangul_lines)
