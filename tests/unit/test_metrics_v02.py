"""A-3: protocol v0.2 metric extensions and group bootstrap (hand-computed cases)."""

from __future__ import annotations

import pytest

from document_intelligence.evaluation.metrics.ocr import GTLineBox, PredLineBox, score_page
from document_intelligence.evaluation.metrics.ocr_ext import (
    aggregate_ext,
    align_ops,
    char_class,
    correction_outcomes,
    line_ext_counts,
    numeric_tokens,
    presence_ext,
    whitespace_counts,
)
from document_intelligence.evaluation.stats import (
    cluster_sizes,
    group_bootstrap_ratio,
    mde_from_se,
    paired_group_bootstrap,
)

Q = [[0, 0], [100, 0], [100, 20], [0, 20]]
Q2 = [[0, 40], [100, 40], [100, 60], [0, 60]]


# ------------------------------------------------------------------- whitespace


def test_whitespace_positions_not_counts() -> None:
    # same number of spaces (1) but at a different position: 0 TP, 1 FP, 1 FN
    assert whitespace_counts("가나 다라", "가나다 라") == (0, 1, 1)
    assert whitespace_counts("가나 다라", "가나 다라") == (1, 0, 0)
    assert whitespace_counts("가나 다라", "가나다라") == (0, 0, 1)  # missing space
    assert whitespace_counts("가나다라", "가 나다라") == (0, 1, 0)  # extra space


def test_whitespace_survives_substitution_but_not_shifted_alignment() -> None:
    # 다 -> 타 substituted, space still between the aligned characters: TP
    assert whitespace_counts("가나 다라", "가나 타라") == (1, 0, 0)
    # deleted character before the space: boundary maps through the alignment
    assert whitespace_counts("가나 다라", "가 다라") == (0, 1, 1)


def test_whitespace_ignores_leading_trailing() -> None:
    assert whitespace_counts(" 가나 ", "가나") == (0, 0, 0)


# ------------------------------------------------------------------- line counts


def test_jamo_cer_counts_final_consonant_as_one() -> None:
    e = line_ext_counts([GTLineBox(Q, "각")], [PredLineBox(Q, "가")])
    assert e["jamo_ed"] == 1 and e["jamo_ref"] == 3  # ᄀ ᅡ ᆨ
    sc = score_page([GTLineBox(Q, "각")], [PredLineBox(Q, "가")])
    assert sc.aligned_ed == 1 and sc.aligned_ref_chars == 1  # syllable CER stays 1/1


def test_ws_insensitive_cer_and_unmatched_lines() -> None:
    gt = [GTLineBox(Q, "ab cd"), GTLineBox(Q2, "xy")]
    e = line_ext_counts(gt, [PredLineBox(Q, "abcd")])
    assert e["nows_ed"] == 2 and e["nows_ref"] == 6  # 0 on the matched line + "xy" missed
    assert e["ws_fn"] == 1 and e["ws_tp"] == 0  # matched line only (unmatched adds no FN)
    assert e["class_err"]["latin"] == 2 and e["class_tot"]["space"] == 1


def test_numeric_tokens_and_exact_match() -> None:
    assert numeric_tokens("총 1,234.5원 (2024.12.01) 7%") == ["1,234.5", "2024.12.01", "7"]
    e = line_ext_counts([GTLineBox(Q, "금액 1,234 원 2024")],
                        [PredLineBox(Q, "금액 1.234 원 2024")])
    assert (e["num_ref"], e["num_hit"]) == (2, 1)


def test_aggregate_ext_whitespace_f1_and_iou() -> None:
    pages = [line_ext_counts([GTLineBox(Q, "a b c")], [PredLineBox(Q, "a bc")]),
             line_ext_counts([GTLineBox(Q, "d e")], [PredLineBox(Q, "d e")])]
    a = aggregate_ext(pages)
    assert a["whitespace"]["tp"] == 2 and a["whitespace"]["fn"] == 1
    assert a["whitespace"]["precision"] == 1.0
    assert a["whitespace"]["recall"] == pytest.approx(2 / 3)
    assert a["box_iou"]["n"] == 2 and a["box_iou"]["p50"] == 1.0


def test_char_class_and_align_ops() -> None:
    assert [char_class(c) for c in "가A1,○ é"] == ["hangul", "latin", "digit", "punct_symbol",
                                                   "punct_symbol", "space", "other"]
    assert [op for op, _, _ in align_ops("abc", "axc")] == ["=", "S", "="]
    assert [op for op, _, _ in align_ops("abc", "ac")] == ["=", "D", "="]


def test_presence_ext_numeric_subset() -> None:
    tests = [{"text": "2024년 예산", "max_diffs": 0, "case_sensitive": True},
             {"text": "예산 안내", "max_diffs": 0, "case_sensitive": True}]
    r = presence_ext(tests, "2024 년 예산\n예산 안내")
    assert r == {"numeric_total": 1, "numeric_passed": 0, "numeric_passed_no_ws": 1}


def test_correction_outcomes_false_correction_rate() -> None:
    gt = ["a", "b", "c", "d"]
    before = ["a", "x", "c", "y"]  # 2 correct, 2 wrong
    after = ["a", "b", "z", "y"]  # fixes b, breaks c
    r = correction_outcomes(before, after, gt)
    assert r["fixed"] == 1 and r["false_corrections"] == 1 and r["net_gain"] == 0
    assert r["false_correction_rate"] == 0.5 and r["fix_rate"] == 0.5 and r["changed"] == 2


# ------------------------------------------------------------------- bootstrap


def test_group_bootstrap_ratio_degenerate_is_exact() -> None:
    g = [f"g{i}" for i in range(5)]
    r = group_bootstrap_ratio(g, [1, 2, 3, 4, 5], [2, 4, 6, 8, 10], n_boot=500)
    assert r["estimate"] == 0.5 and r["ci"] == [pytest.approx(0.5), pytest.approx(0.5)]


def test_paired_bootstrap_detects_consistent_improvement() -> None:
    groups = [f"g{i}" for i in range(30)]
    den = [10] * 30
    a = [5] * 30
    b = [6] * 30  # every group +0.1
    r = paired_group_bootstrap(groups, a, den, b, den, n_boot=2000, seed=1)
    assert r["diff"] == pytest.approx(0.1)
    assert r["ci"][0] == pytest.approx(0.1) and r["ci_excludes_0"]


def test_paired_bootstrap_noise_includes_zero_and_is_deterministic() -> None:
    groups = [f"g{i}" for i in range(20)]
    den = [10] * 20
    a = [5] * 20
    b = [6 if i % 2 else 4 for i in range(20)]  # symmetric +-0.1 -> mean 0
    r1 = paired_group_bootstrap(groups, a, den, b, den, n_boot=2000, seed=3)
    r2 = paired_group_bootstrap(groups, a, den, b, den, n_boot=2000, seed=3)
    assert r1 == r2
    assert r1["ci"][0] < 0 < r1["ci"][1] and not r1["ci_excludes_0"]
    assert r1["mde"] == pytest.approx(mde_from_se(r1["se"]))


def test_bootstrap_resamples_groups_not_units() -> None:
    # one group with 20 identical units must behave like one unit. With 5 groups (one big
    # with ratio 1, four small with ratio 0) the replicate whose draw contains no "big" group
    # has ratio 0 and the one with only "big" has ratio 1, so the 95% CI is wide; treating the
    # 24 units as independent would give a narrow interval around 20/24.
    groups = ["big"] * 20 + ["s1", "s2", "s3", "s4"]
    num = [1] * 20 + [0] * 4
    den = [1] * 24
    r = group_bootstrap_ratio(groups, num, den, n_boot=4000, seed=0)
    assert r["groups"] == 5
    assert r["ci"][0] == pytest.approx(0.0) and r["ci"][1] > 0.9


def test_mde_formula_and_cluster_sizes() -> None:
    assert mde_from_se(1.0) == pytest.approx(1.959964 + 0.841621, rel=1e-5)
    assert cluster_sizes(["a", "a", "b"]) == {"groups": 2, "units": 3, "largest_group": 2,
                                              "largest_share": pytest.approx(2 / 3)}


def test_score_sample_v02_keeps_v01_numbers() -> None:
    from document_intelligence.evaluation.ocr_bench import PageRun, score_sample
    from document_intelligence.evaluation.ocr_data import OCRSample

    s = OCRSample(id="p", dataset="t", image="p.png", width=100, height=100, dpi=200,
                  language="ko", kind="k", synthetic=True,
                  gt_lines=[{"quad": Q, "text": "가나 다", "axis_aligned": True}],
                  gt_text="가나 다",
                  presence=[{"text": "가나 다", "max_diffs": 0, "case_sensitive": True}])
    run = PageRun([PredLineBox(Q, "가나다")], [1.0])
    v1 = score_sample(s, run)
    v2 = score_sample(s, run, protocol="v0.2")
    assert {k: v for k, v in v2.items() if k != "ext"} == v1
    assert v2["ext"]["protocol"] == "ocr-eval-v0.2"
    assert v2["ext"]["presence"]["tests"] == [[0, 1]]
    with pytest.raises(ValueError):
        score_sample(s, run, protocol="v9")
