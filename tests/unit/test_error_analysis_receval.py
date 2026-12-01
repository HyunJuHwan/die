"""A-4 / A-7: crop jitter geometry, GT-crop line scores, error taxonomy helpers."""

from __future__ import annotations

import pytest

pytest.importorskip("numpy")

from document_intelligence.evaluation.ocr_data import OCRSample
from document_intelligence.evaluation.ocr_error_analysis import (
    best_substring_alignment,
    jamo_near,
    kdoc_failures,
    line_level,
)
from document_intelligence.evaluation.ocr_recog_eval import (
    jitter_variants,
    line_scores,
    move_quad,
)

R = [[10.0, 10.0], [110.0, 10.0], [110.0, 30.0], [10.0, 30.0]]


def test_jitter_variants_count_and_names() -> None:
    v = jitter_variants(1)
    assert len(v) == 8 + 2  # 8 neighbour shifts + grow/shrink by 1
    assert {n for n, *_ in v} >= {"t+1+0", "t-1-1", "g+1", "g-1"}
    assert len(jitter_variants(2)) == 24 + 4
    assert jitter_variants(0) == []


def test_move_quad_translate_and_grow_rectangle() -> None:
    assert move_quad(R, 1, -1, 0) == [[11, 9], [111, 9], [111, 29], [11, 29]]
    g = move_quad(R, 0, 0, 2)
    assert [c for p in g for c in p] == pytest.approx([8, 8, 112, 8, 112, 32, 8, 32])
    s = move_quad(R, 0, 0, -1)
    assert [c for p in s for c in p] == pytest.approx([11, 11, 109, 11, 109, 29, 11, 29])


def test_line_scores() -> None:
    sc = line_scores("가나 다", "가나다")
    assert sc["ed"] == 1 and sc["ref"] == 4 and sc["exact"] == 0
    assert (sc["ws_tp"], sc["ws_fp"], sc["ws_fn"]) == (0, 0, 1)
    assert line_scores("abc", "abc")["exact"] == 1


def test_jamo_near() -> None:
    assert jamo_near("각", "갂")  # same initial + vowel
    assert jamo_near("가", "거") is True  # same initial + no final
    assert not jamo_near("가", "너")
    assert not jamo_near("a", "가")


def test_best_substring_alignment_free_ends() -> None:
    d, ops = best_substring_alignment("예산안", "올해 예산 안내")
    assert d == 1  # free start and end in the haystack; one edit (space or last char)
    assert sum(o != "=" for o, *_ in ops) == 1
    assert best_substring_alignment("abc", "xxabcxx")[0] == 0


def _kdoc(tests: list[str]) -> OCRSample:
    return OCRSample(id="k0", dataset="kdoc_ko", image="k0.png", width=1, height=1, dpi=200,
                     language="ko", kind="Reports", synthetic=False,
                     presence=[{"text": t, "max_diffs": 0, "case_sensitive": True, "id": t}
                               for t in tests])


def test_kdoc_failure_causes_are_exclusive_and_ordered() -> None:
    s = _kdoc(["예산 안내", "「공지」", "완전히 없는 문장입니다", "총 12개 항목", "대한민국"])
    hyp = "예산안내\n[공지]\n총 13개 항목\n대한민국"
    res = kdoc_failures([{"id": "k0", "pred": [{"text": hyp}]}], {"k0": s},
                        charset=set("예산안내공지총개항목대한민국완전히없는문장입니다123[] "))
    assert res["causes"] == {"spacing_only": 1, "uncoverable": 1, "missing": 1, "other": 1,
                             "pass": 1}
    assert res["vocabulary"]["missing_chars"] == [("「", 1), ("」", 1)]
    assert res["numeric_tests"]["other"] == 1
    assert res["other_subtypes_tests"] == {"digit": 1}
    assert res["whitespace_ops_in_spacing_only"]["missing_space"] == 1


def test_line_level_taxonomy() -> None:
    s = OCRSample(id="p", dataset="smoke", image="p.png", width=200, height=200, dpi=200,
                  language="ko", kind="ko_text", synthetic=True,
                  gt_lines=[{"quad": R, "text": "가나 1,000원"},
                            {"quad": [[10, 50], [110, 50], [110, 70], [10, 70]], "text": "결과"},
                            {"quad": [[10, 90], [110, 90], [110, 110], [10, 110]],
                             "text": "빠짐"}])
    pred = [{"quad": R, "text": "가나 1.000원"},
            {"quad": [[10, 50], [110, 50], [110, 70], [10, 70]], "text": "겨과"},
            {"quad": [[150, 150], [190, 150], [190, 170], [150, 170]], "text": "잡음"}]
    res = line_level([{"id": "p", "pred": pred}], {"p": s})["counts"]
    assert res["missing_detection"] == 1 and res["false_positive"] == 1
    assert res["err:number"] == 1 and res["err:korean_jamo"] == 1
    assert res["wrong_text"] == 2
