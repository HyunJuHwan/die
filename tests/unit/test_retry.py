"""EXP-011 selective retry: budget, replacement rule, original kept, UNCERTAIN flag."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from document_intelligence.ocr.ctc import DecodePolicy  # noqa: E402
from document_intelligence.ocr.postprocess import OCRLine  # noqa: E402
from document_intelligence.pipeline.retry import (  # noqa: E402
    RetryPolicy,
    retry_page,
    select_lines,
)

POL = RetryPolicy(a=1.0, b=0.0, tau=0.7, delta=0.05, variants=("pad2",))  # identity calibrator


def test_select_lines_budget_and_order() -> None:
    confs = [0.9, 0.1, 0.5, 0.3, 0.95, 0.6]
    assert select_lines(confs, 0.7, 0.30) == [1, 3]  # ceil(0.3 * 6) = 2, lowest first
    assert select_lines(confs, 0.7, 1.0) == [1, 3, 2, 5]
    assert select_lines(confs, 0.05, 1.0) == []


def test_identity_calibrator() -> None:
    assert POL.calibrated([0.6, 0.8]) == pytest.approx(0.7)
    assert POL.calibrated([]) == 0.0


def _line(text: str, probs: list[float]) -> OCRLine:
    return OCRLine(quad=np.array([[2.0, 2.0], [40.0, 2.0], [40.0, 12.0], [2.0, 12.0]]),
                   text_raw=text, text=text, det_score=0.9,
                   rec_score=sum(probs) / len(probs), char_scores=probs)


class FakeRec:
    def __init__(self, outputs: list[tuple[str, list[float]]]) -> None:
        self.outputs = outputs
        self.calls: list[int] = []
        self.charset = SimpleNamespace(tokens=["", "a", " "], has_space=True)
        self.policy = DecodePolicy(space_bias_ko=2.0)

    def recognize(self, crops: list[Any]) -> Any:
        self.calls.append(len(crops))
        outs = self.outputs[:len(crops)]
        return SimpleNamespace(hypotheses=[SimpleNamespace(char_probs=p) for _, p in outs],
                               texts_raw=[t for t, _ in outs])


def test_retry_replaces_only_with_enough_gain_and_keeps_the_original() -> None:
    img = np.full((20, 50, 3), 255, dtype=np.uint8)
    lines = [_line("bad", [0.3, 0.4]),        # conf 0.35 -> retried, candidate 0.9 -> replaced
             _line("meh", [0.6, 0.62]),       # conf 0.61 -> retried, candidate 0.63 < +delta
             _line("good", [0.99, 0.98])]     # conf 0.985 -> not retried
    boxes = [SimpleNamespace(quad=ln.quad) for ln in lines]
    rec = FakeRec([("fixed", [0.9, 0.9]), ("other", [0.63, 0.63])])
    pol = RetryPolicy(a=1.0, b=0.0, tau=0.7, delta=0.05, max_fraction=1.0, variants=("pad2",))
    st = retry_page(SimpleNamespace(recognizer=rec), img, boxes, lines, pol)
    assert (st.triggered, st.retried, st.replaced) == (2, 2, 1)
    assert lines[0].text == "fixed" and lines[0].corrections[0]["original"] == "bad"
    assert lines[0].corrections[0]["reason"] == "selective_retry:pad2"
    assert "retry_replaced:pad2" in lines[0].flags and "uncertain" not in lines[0].flags
    assert lines[1].text == "meh" and not lines[1].corrections
    assert "uncertain" in lines[1].flags  # still below tau, text unchanged
    assert lines[2].flags == [] and lines[2].text == "good"
    assert rec.calls == [2]  # one batched re-recognition, one round


def test_empty_candidate_never_replaces() -> None:
    img = np.full((20, 50, 3), 255, dtype=np.uint8)
    lines = [_line("bad", [0.3, 0.4])]
    rec = FakeRec([("  ", [0.99, 0.99])])
    pol = RetryPolicy(a=1.0, b=0.0, tau=0.7, delta=0.05, max_fraction=1.0, variants=("pad2",))
    retry_page(SimpleNamespace(recognizer=rec), img, [SimpleNamespace(quad=lines[0].quad)],
               lines, pol)
    assert lines[0].text == "bad" and "uncertain" in lines[0].flags


def test_policy_from_config_validates(tmp_path: Path) -> None:
    cal = {"recognition_line_e2e": {"feature": "mean",
                                    "calibrator": {"method": "platt", "a": 0.4, "b": -0.9}}}
    (tmp_path / "c.json").write_text(json.dumps(cal), encoding="utf-8")
    p = RetryPolicy.from_config({"calibrator": "c.json", "tau": 0.6, "delta": 0.05}, tmp_path)
    assert p.variants == ("beam", "pad2", "pad1", "rot180") and p.max_fraction == 0.30
    with pytest.raises(ValueError):
        RetryPolicy.from_config({"calibrator": "c.json", "tau": 0.6, "delta": 0.05,
                                 "variants": ["zoom"]}, tmp_path)


def test_retry_config_keeps_default_hash() -> None:
    from document_intelligence.pipeline.dococr import V02_FIELDS, DocOCRConfig

    assert V02_FIELDS["retry"] is None and DocOCRConfig().retry is None


def test_same_text_candidate_changes_nothing() -> None:
    img = np.full((20, 50, 3), 255, dtype=np.uint8)
    lines = [_line("bad", [0.3, 0.4])]
    rec = FakeRec([("bad", [0.99, 0.99])])
    pol = RetryPolicy(a=1.0, b=0.0, tau=0.7, delta=0.05, max_fraction=1.0, variants=("pad2",))
    st = retry_page(SimpleNamespace(recognizer=rec), img, [SimpleNamespace(quad=lines[0].quad)],
                    lines, pol)
    assert st.replaced == 0 and not lines[0].corrections
    assert lines[0].char_scores == [0.3, 0.4] and "retry_same_text" in lines[0].flags
