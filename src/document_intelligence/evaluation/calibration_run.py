"""EXP-010 measurement entry (pre-registered b1c39f4).

    .venv-ml\\Scripts\\python -m document_intelligence.evaluation.calibration_run --out DIR \\
        --purpose "<why the KDoc validation role is read>"

Fit (never KDoc): smoke_calib (synthetic seeds 2-5) + DocLayNet v0.2 Tuning. Evaluate: DocLayNet
legacy, smoke seed-1 legacy pages, KDoc validation (logged) and KDoc legacy (presence proxy).
Writes the fitted calibrators (no document text) and the per-unit report; per-line feature
records go to the raw directory (git-ignored; they carry no text either).
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from document_intelligence.evaluation import calibration as cal

LINE_FEATURES = ("mean", "min", "geo")


def _sets() -> dict[str, list[Any]]:
    from document_intelligence.evaluation.ocr_data import load_samples
    from document_intelligence.evaluation.ocr_profiles import load_profile

    tuning = load_profile("tuning")
    legacy = load_profile("legacy_full")
    return {
        "fit_smoke_calib": load_samples("smoke_calib"),
        "fit_doclaynet_tuning": tuning["doclaynet_en_v02"],
        "eval_doclaynet_legacy": legacy["doclaynet_en"],
        "eval_smoke_seed1": [s for s in legacy["smoke"] if s.id.split("#")[0].endswith("-001")],
        "eval_kdoc_legacy": legacy["kdoc_ko"],
    }


def _report(records: list[dict[str, Any]], raw_key: str, calib: Any, feature: str
            ) -> dict[str, Any]:
    raw = [r[raw_key] for r in records]
    y = [r["correct"] for r in records]
    cp = [float(v) for v in calib.predict([r[feature] for r in records])] if records else []
    for r, c in zip(records, cp, strict=True):
        r["_cal"] = c
    out: dict[str, Any] = {"raw": cal.summary(raw, y), "calibrated": cal.summary(cp, y),
                           "reliability_raw": cal.reliability(raw, y),
                           "reliability_calibrated": cal.reliability(cp, y)}
    if records:
        out["ece_diff"] = cal.group_bootstrap_diff(
            records, lambda rs: cal.ece([x[raw_key] for x in rs], [x["correct"] for x in rs])
            - cal.ece([x["_cal"] for x in rs], [x["correct"] for x in rs]))
        out["brier_diff"] = cal.group_bootstrap_diff(
            records, lambda rs: cal.brier([x[raw_key] for x in rs], [x["correct"] for x in rs])
            - cal.brier([x["_cal"] for x in rs], [x["correct"] for x in rs]))
        out["feature_auroc"] = {f: cal.auroc([r[f] for r in records], y)
                                for f in LINE_FEATURES if f in records[0]}
    return out


def _chars(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in records:
        if r.get("char_correct") is None:
            continue
        for p, c in zip(r["char_probs"], r["char_correct"], strict=True):
            out.append({"group": r["group"], "p": p, "correct": c})
    return out


def run(out_dir: Path, purpose: str, log: Any = print) -> dict[str, Any]:
    from document_intelligence.evaluation import ocr_profiles as op
    from document_intelligence.pipeline.dococr import DocOCRConfig, DocOCREngine

    out_dir.mkdir(parents=True, exist_ok=True)
    eng = DocOCREngine(DocOCRConfig(device="cuda"))
    eng.load()
    sets = _sets()
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    # held-out access is logged exactly like a benchmark run (approval §2)
    op.log_heldout_access("validation", f"calib-{run_id}", purpose, ["dococr-cuda (v0.2-B)"])
    sets["eval_kdoc_validation"] = op.load_profile("validation")["kdoc_ko_v02"]
    g = op.group_of
    gt: dict[str, list[dict[str, Any]]] = {}
    det: dict[str, list[dict[str, Any]]] = {}
    e2e: dict[str, list[dict[str, Any]]] = {}
    kd: dict[str, list[dict[str, Any]]] = {}
    for name, samples in sets.items():
        log(f"[calib] {name}: {len(samples)} pages")
        if name.startswith("eval_kdoc"):
            kd[name] = cal.collect_kdoc_tests(samples, eng, g)
            continue
        gt[name] = cal.collect_gtcrop(samples, eng, g)
        det[name], e2e[name] = cal.collect_e2e(samples, eng, g)
    fit_gt = gt["fit_smoke_calib"] + gt["fit_doclaynet_tuning"]
    fit_e2e = e2e["fit_smoke_calib"] + e2e["fit_doclaynet_tuning"]
    fit_det = det["fit_smoke_calib"] + det["fit_doclaynet_tuning"]
    sel_gt = cal.select_calibrator(fit_gt, LINE_FEATURES)
    sel_e2e = cal.select_calibrator(fit_e2e, LINE_FEATURES)
    sel_det = cal.select_calibrator(fit_det, ["det_score"], methods=("isotonic",))
    fit_chars = _chars(fit_gt)
    sel_char = cal.select_calibrator(fit_chars, ["p"], methods=("isotonic",))
    calibrators = {"recognition_line_gtcrop": sel_gt, "recognition_line_e2e": sel_e2e,
                   "detection_box": sel_det, "recognition_char": sel_char,
                   "fit_data": {k: len(v) for k, v in gt.items() if k.startswith("fit")},
                   "kdoc_used_for_fit": False, "run_id": run_id}
    report: dict[str, Any] = {"run_id": run_id, "calibrators": calibrators, "units": {}}
    for name in ("eval_doclaynet_legacy", "eval_smoke_seed1"):
        c_gt = cal.calibrator_from_dict(sel_gt["calibrator"])
        c_e2e = cal.calibrator_from_dict(sel_e2e["calibrator"])
        c_det = cal.calibrator_from_dict(sel_det["calibrator"])
        c_ch = cal.calibrator_from_dict(sel_char["calibrator"])
        report["units"][name] = {
            "line_gtcrop": _report(gt[name], "mean", c_gt, sel_gt["feature"]),
            "line_e2e": _report(e2e[name], "mean", c_e2e, sel_e2e["feature"]),
            "detection": _report(det[name], "det_score", c_det, "det_score"),
            "char": _report(_chars(gt[name]), "p", c_ch, "p"),
        }
    for name, recs in kd.items():
        located = [r for r in recs if r["located"]]
        report["units"][name] = {
            "kdoc_proxy": _report(located, "mean", cal.calibrator_from_dict(
                sel_e2e["calibrator"]), sel_e2e["feature"]),
            "tests": len(recs), "located": len(located)}
    # fit-set summaries (in-sample, for reference only)
    report["fit_in_sample"] = {"line_gtcrop_raw": cal.summary([r["mean"] for r in fit_gt],
                                                             [r["correct"] for r in fit_gt])}
    (out_dir / "records.json").write_text(json.dumps(
        {"gtcrop": gt, "det": det, "e2e": e2e, "kdoc": kd}, default=str), encoding="utf-8")
    (out_dir / "report.json").write_text(json.dumps(report, indent=1, default=str),
                                         encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - measurement entry
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--purpose", required=True)
    ap.add_argument("--calibrators-out", help="write the fitted calibrators (JSON) here")
    a = ap.parse_args(argv)
    from document_intelligence.evaluation.measure_lock import measurement_lock

    with measurement_lock("EXP-010 calibration run"):
        rep = run(Path(a.out), a.purpose, log=lambda m: print(m, file=sys.stderr))
    if a.calibrators_out:
        Path(a.calibrators_out).write_text(json.dumps(rep["calibrators"], indent=1),
                                           encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "units"}, default=str)[:2000])
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
