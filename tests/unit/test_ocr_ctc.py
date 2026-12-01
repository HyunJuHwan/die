"""CTC decoder tests: collapse rules, confidence, forward algorithm, prefix beam search."""

import itertools
import math

import pytest

np = pytest.importorskip("numpy")

from document_intelligence.ocr.charset import Charset, CharsetMismatchError  # noqa: E402
from document_intelligence.ocr.ctc import (  # noqa: E402
    beam_decode,
    check_distribution,
    forced_alignment,
    greedy_decode,
    prefix_beam_search,
    sequence_log_prob,
)


def onehot_path(path: list[int], c: int, p: float = 0.9) -> "np.ndarray":
    y = np.full((len(path), c), (1 - p) / (c - 1), dtype=np.float32)
    for t, k in enumerate(path):
        y[t, k] = p
    return y


def collapse(path: tuple[int, ...], blank: int = 0) -> tuple[int, ...]:
    out = []
    prev = None
    for k in path:
        if k != prev and k != blank:
            out.append(k)
        prev = k
    return tuple(out)


def brute_force_label_probs(y: "np.ndarray") -> dict[tuple[int, ...], float]:
    t, c = y.shape
    probs: dict[tuple[int, ...], float] = {}
    for path in itertools.product(range(c), repeat=t):
        p = float(np.prod([y[i, k] for i, k in enumerate(path)]))
        lab = collapse(path)
        probs[lab] = probs.get(lab, 0.0) + p
    return probs


def random_dist(rng: "np.random.Generator", t: int, c: int) -> "np.ndarray":
    x = rng.normal(size=(t, c)) * 2
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


@pytest.mark.parametrize(("path", "labels"), [
    ([1, 1, 0, 1], [1, 1]),  # blank separates a doubled letter
    ([1, 1, 1], [1]),  # repeats collapse
    ([0, 0, 0], []),  # all blank
    ([2, 0, 3, 3, 0, 0, 2], [2, 3, 2]),
    ([1, 2, 1, 2], [1, 2, 1, 2]),
])
def test_greedy_collapse(path: list[int], labels: list[int]) -> None:
    h = greedy_decode(onehot_path(path, 4))[0]
    assert h.indices == labels
    assert len(h.char_frames) == len(labels)


def test_greedy_confidence_uses_first_frame_of_each_run() -> None:
    y = np.array([[0.1, 0.9, 0.0], [0.4, 0.6, 0.0], [0.9, 0.05, 0.05], [0.2, 0.0, 0.8]],
                 dtype=np.float32)
    h = greedy_decode(y)[0]
    assert h.indices == [1, 2]
    assert h.char_probs == pytest.approx([0.9, 0.8])  # first frame of run "1 1" is 0.9
    assert h.char_max_probs == pytest.approx([0.9, 0.8])
    assert h.char_frames == [(0, 2), (3, 4)]
    assert h.mean_conf == pytest.approx(0.85)
    assert h.min_conf == pytest.approx(0.8)
    assert h.geo_mean_conf == pytest.approx(math.sqrt(0.9 * 0.8))
    assert greedy_decode(onehot_path([0, 0], 3))[0].mean_conf == 0.0  # empty -> 0


def test_forward_algorithm_matches_brute_force() -> None:
    rng = np.random.default_rng(0)
    for _ in range(5):
        y = random_dist(rng, 5, 3)
        bf = brute_force_label_probs(y)
        for lab, p in bf.items():
            assert math.exp(sequence_log_prob(y, list(lab))) == pytest.approx(p, rel=1e-6)
        assert sum(bf.values()) == pytest.approx(1.0, rel=1e-6)


def test_beam_search_finds_most_probable_label_sequence() -> None:
    rng = np.random.default_rng(1)
    for _ in range(10):
        y = random_dist(rng, 5, 3)
        bf = brute_force_label_probs(y)
        best = max(bf.items(), key=lambda kv: kv[1])
        res = prefix_beam_search(y, beam=16, prune_log=-1e9)
        assert tuple(res[0][0]) == best[0]
        assert math.exp(res[0][1]) == pytest.approx(best[1], rel=1e-6)


def test_beam_beats_greedy_on_classic_example() -> None:
    """Best path is "– –" (empty) but the label "a" has more total mass:
    p(–,–) = 0.36; p("a") = 0.4·0.4 + 0.4·0.6 + 0.6·0.4 = 0.64."""
    y = np.array([[0.6, 0.4], [0.6, 0.4]], dtype=np.float32)
    assert greedy_decode(y)[0].indices == []
    res = prefix_beam_search(y, beam=4, prune_log=-1e9)
    assert res[0][0] == [1]
    assert math.exp(res[0][1]) == pytest.approx(0.64)
    hyp = beam_decode(y, beam=4)[0]
    assert hyp.indices == [1] and hyp.extras["greedy_agrees"] == 0.0


def test_forced_alignment_spans_are_ordered() -> None:
    y = onehot_path([0, 2, 2, 0, 3, 0, 3], 4)
    spans = forced_alignment(y, [2, 3, 3])
    assert spans == [(1, 3), (4, 5), (6, 7)]


def test_charset_layout_and_mismatch() -> None:
    cs = Charset.for_ctc(["가", "a", "1"], use_space_char=True)
    assert cs.num_classes == 5
    assert cs.tokens[0] == "<blank>" and cs.tokens[-1] == " "
    assert cs.decode_indices([1, 0, 2, 4, 3]) == "가a 1"
    assert cs.encode("a1") == [2, 3]
    cs.check_classes(5)
    with pytest.raises(CharsetMismatchError):
        cs.check_classes(6)
    with pytest.raises(ValueError, match="duplicate"):
        Charset.for_ctc(["a", "a"])


def test_charset_covers_hangul_via_conjoining_jamo() -> None:
    cs = Charset.for_ctc(["ᄒ", "ᅡ", "ᆫ", "a"])
    ok, missing = cs.covers("한a")
    assert ok and not missing
    assert cs.covers("글")[0] is False


def test_check_distribution() -> None:
    assert check_distribution(random_dist(np.random.default_rng(0), 4, 5))
    assert not check_distribution(np.ones((3, 4), np.float32))
