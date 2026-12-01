"""OCR metrics: detection matching, E2E, aligned CER, presence (Myers vs DP)."""

import random

import pytest

pytest.importorskip("numpy")

from document_intelligence.evaluation.metrics.ocr import (
    GTLineBox,
    PredLineBox,
    aggregate,
    myers_substring_distance,
    presence_pass,
    score_page,
    substring_edit_distance,
)


def box(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def test_substring_distance_hand_cases() -> None:
    assert substring_edit_distance("abc", "xxabcxx") == 0
    assert substring_edit_distance("abc", "xxabxcx") == 1
    assert substring_edit_distance("abc", "") == 3
    assert substring_edit_distance("", "zz") == 0
    assert myers_substring_distance("한국어", "이것은 한국어 문서") == 0
    assert myers_substring_distance("한국어", "이것은 한극어 문서") == 1


def test_myers_equals_dp_on_random_strings() -> None:
    rng = random.Random(0)
    for _ in range(400):
        a = "".join(rng.choice("abc가") for _ in range(rng.randint(1, 70)))
        b = "".join(rng.choice("abc가 ") for _ in range(rng.randint(0, 120)))
        assert myers_substring_distance(a, b) == substring_edit_distance(a, b)


def test_presence_normalises_whitespace() -> None:
    ok, d = presence_pass("운영일시 : 화-일", "기타\n운영일시  :  화-일 10:00", max_diffs=0)
    assert ok and d == 0
    assert presence_pass("ABC", "xabcx", 0, case_sensitive=False)[0]
    assert not presence_pass("ABC", "xabcx", 0)[0]


def test_score_page_detection_and_e2e() -> None:
    gt = [GTLineBox(box(0, 0, 100, 20), "hello world"), GTLineBox(box(0, 40, 100, 60), "foo"),
          GTLineBox(box(0, 80, 100, 100), "unread")]
    pred = [PredLineBox(box(1, 1, 99, 21), "hello world"),
            PredLineBox(box(0, 41, 100, 61), "fob"),
            PredLineBox(box(200, 0, 300, 20), "spurious")]
    s = score_page(gt, pred)
    assert (s.det_tp, s.e2e_tp, s.n_gt, s.n_pred) == (2, 1, 3, 3)
    agg = aggregate([s])
    assert agg["det"]["precision"] == pytest.approx(2 / 3)
    assert agg["det"]["recall"] == pytest.approx(2 / 3)
    assert agg["e2e"]["hmean"] == pytest.approx(1 / 3)
    assert agg["matched_cer"] == pytest.approx(1 / 14)  # one substitution over 11 + 3 chars
    # aligned: 1 (fob) + 6 (unread missed) + 8 (spurious inserted) over 20 GT chars
    assert agg["aligned_cer"] == pytest.approx(15 / 20)
    assert agg["bow"]["recall"] == pytest.approx(2 / 4)


def test_rotated_prediction_vs_axis_aligned_gt_uses_envelope() -> None:
    gt = [GTLineBox(box(0, 0, 1000, 80), "x")]  # envelope of a 3-degree skewed line
    pred = [PredLineBox([[0, 52], [998, 0], [1000, 28], [2, 80]], "x")]
    assert score_page(gt, pred).det_tp == 1


def test_ignored_gt_removes_matched_prediction() -> None:
    gt = [GTLineBox(box(0, 0, 100, 20), "a"), GTLineBox(box(0, 40, 100, 60), "", ignore=True)]
    pred = [PredLineBox(box(0, 0, 100, 20), "a"), PredLineBox(box(0, 40, 100, 60), "zz")]
    s = score_page(gt, pred)
    assert (s.n_gt, s.n_pred, s.det_tp) == (1, 1, 1)


def test_merge_cells_into_lines_dedupes_and_merges() -> None:
    from document_intelligence.evaluation.ocr_data import merge_cells_into_lines

    cells = [
        {"x0": 0, "y0": 0, "x1": 50, "y1": 10, "text": "Name"},
        {"x0": 0.5, "y0": 0.2, "x1": 50.5, "y1": 10.2, "text": "Name"},  # overprinted copy
        {"x0": 55, "y0": 0, "x1": 90, "y1": 10, "text": "field"},  # gap 5 < height 10
        {"x0": 200, "y0": 0, "x1": 260, "y1": 10, "text": "far"},  # gap 110 -> new line
        {"x0": 0, "y0": 30, "x1": 40, "y1": 40, "text": "next"},
    ]
    lines = merge_cells_into_lines(cells)
    texts = sorted(ln["text"] for ln in lines)
    assert texts == ["Name field", "far", "next"]


def test_alignment_ops_and_char_classes() -> None:
    from document_intelligence.evaluation.ocr_analysis import align_ops, char_class

    ops = align_ops("작성, 미작성", "작성,미작성")
    assert [o for o in ops if o[0] != "="] == [("D", " ", None)]
    ops = align_ops("○사례", "C사례")
    assert ops[0] == ("S", "○", "C")
    assert [char_class(c) for c in "가A1,○ "] == ["hangul", "latin", "digit", "punct_symbol",
                                                 "punct_symbol", "space"]
