"""EXP-010: calibration metrics and calibrators (hand-checked values)."""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")

from document_intelligence.evaluation.calibration import (  # noqa: E402
    Isotonic,
    Platt,
    _align_correct,
    auroc,
    brier,
    calibrator_from_dict,
    ece,
    group_bootstrap_diff,
    group_folds,
    risk_coverage,
    select_calibrator,
)


def test_ece_and_brier_by_hand() -> None:
    conf = [0.9, 0.9, 0.2, 0.2]
    y = [1, 0, 0, 0]
    # bins: 0.9 -> acc 0.5 (gap 0.4, 2 items); 0.2 -> acc 0 (gap 0.2, 2 items)
    assert ece(conf, y) == pytest.approx((0.4 * 2 + 0.2 * 2) / 4)
    assert brier(conf, y) == pytest.approx((0.01 + 0.81 + 0.04 + 0.04) / 4)
    assert ece([1.0, 0.0], [1, 0]) == pytest.approx(0.0)


def test_auroc_ties_and_extremes() -> None:
    assert auroc([0.9, 0.8, 0.1], [1, 1, 0]) == 1.0
    assert auroc([0.1, 0.8, 0.9], [1, 1, 0]) == 0.0
    assert auroc([0.1, 0.9, 0.5], [1, 1, 0]) == pytest.approx(0.5)
    assert auroc([0.5, 0.5], [1, 0]) == 0.5
    assert math.isnan(auroc([0.5], [1]))


def test_risk_coverage() -> None:
    rc = risk_coverage([0.9, 0.8, 0.7, 0.1], [1, 1, 0, 0])
    # risks at k=1..4: 0, 0, 1/3, 1/2 -> mean 0.2083
    assert rc["aurc"] == pytest.approx((0 + 0 + 1 / 3 + 0.5) / 4)
    assert rc["coverage_at_95"] == 0.5


def test_isotonic_is_monotone_and_pools_violators() -> None:
    cal = Isotonic().fit([0.1, 0.2, 0.3, 0.4], [0, 1, 0, 1])
    assert cal.ys == [0.0, 0.5, 1.0]
    p = cal.predict([0.0, 0.25, 1.0])
    assert list(p) == sorted(p)
    assert calibrator_from_dict(cal.to_dict()).predict([0.25])[0] == pytest.approx(p[1])


def test_platt_recovers_a_known_mapping() -> None:
    rng = np.random.default_rng(0)
    x = rng.uniform(0.01, 0.99, size=20000)
    true = 1 / (1 + np.exp(-(0.5 * np.log(x / (1 - x)) - 1.0)))
    y = (rng.uniform(size=x.size) < true).astype(float)
    cal = Platt().fit(x, y)
    assert cal.a == pytest.approx(0.5, abs=0.05) and cal.b == pytest.approx(-1.0, abs=0.05)
    again = calibrator_from_dict(cal.to_dict())
    assert again.predict([0.3])[0] == pytest.approx(cal.predict([0.3])[0])


def test_group_folds_keep_groups_together() -> None:
    groups = ["a", "a", "b", "c", "c", "d", "e"]
    folds = group_folds(groups, 3)
    where = {}
    for f, idx in enumerate(folds):
        for i in idx:
            where.setdefault(groups[i], set()).add(f)
    assert all(len(v) == 1 for v in where.values())
    assert sorted(i for f in folds for i in f) == list(range(len(groups)))


def test_select_calibrator_uses_only_given_records_and_is_deterministic() -> None:
    rng = np.random.default_rng(1)
    recs = []
    for g in range(20):
        for _ in range(30):
            m = rng.uniform(0.5, 1.0)
            recs.append({"group": f"g{g}", "mean": m, "min": m * 0.8,
                         "correct": int(rng.uniform() < m ** 3)})
    a = select_calibrator(recs, ["mean", "min"])
    b = select_calibrator(recs, ["mean", "min"])
    assert a == b and a["feature"] in ("mean", "min") and set(a["cv_brier"]) == {
        "mean|platt", "mean|isotonic", "min|platt", "min|isotonic"}


def test_group_bootstrap_insufficient_and_sign() -> None:
    recs = [{"group": "g1", "v": 1.0}, {"group": "g2", "v": 1.0}]
    r = group_bootstrap_diff(recs, lambda rs: sum(x["v"] for x in rs) / len(rs), n=100)
    assert r["ci"] == [None, None] and "insufficient" in r["verdict"]
    recs = [{"group": f"g{i}", "v": 1.0 + i * 0.01} for i in range(8)]
    r = group_bootstrap_diff(recs, lambda rs: sum(x["v"] for x in rs) / len(rs), n=200)
    assert r["verdict"] == "improved" and r["ci"][0] > 0


def test_align_correct() -> None:
    assert _align_correct("abc", "abc") == [1, 1, 1]
    assert _align_correct("abx", "abc") == [1, 1, 0]
    assert _align_correct("ab c", "abc") == [1, 1, 0, 1]
    assert _align_correct("", "abc") == []


def test_run_report_on_synthetic_records() -> None:
    from document_intelligence.evaluation.calibration_run import _chars, _report

    rng = np.random.default_rng(3)
    recs = []
    for g in range(8):
        for _ in range(40):
            m = float(rng.uniform(0.6, 1.0))
            recs.append({"group": f"g{g}", "mean": m, "min": m * 0.9, "geo": m * 0.95,
                         "correct": int(rng.uniform() < m ** 4),
                         "char_probs": [m, m], "char_correct": [1, 0]})
    c = Isotonic().fit([r["min"] for r in recs], [r["correct"] for r in recs])
    rep = _report(recs, "mean", c, "min")
    assert rep["calibrated"]["ece"] <= rep["raw"]["ece"]
    assert rep["brier_diff"]["groups"] == 8 and set(rep["feature_auroc"]) == {"mean", "min", "geo"}
    assert len(_chars(recs)) == 2 * len(recs)


def test_platt_does_not_diverge_on_nearly_separable_data() -> None:
    """Reproduction (EXP-010 run 1): undamped Newton diverged (a ~ 5e10) when confidences were
    almost separable; the fitted map must stay finite and not be worse than the raw score."""
    rng = np.random.default_rng(0)
    x = 1 - 10 ** rng.uniform(-6, -0.3, 1300)  # heavy mass near 1 (like recogniser confidence)
    y = (rng.uniform(size=1300) < 0.2 + 0.7 * (x > 0.95)).astype(float)  # step-like accuracy
    cal = Platt().fit(x, y)
    assert abs(cal.a) < 100 and abs(cal.b) < 1000
    assert brier(cal.predict(x), y) <= brier(x, y) + 1e-9
