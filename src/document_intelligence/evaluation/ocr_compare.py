"""Paired comparison of two OCR systems on the same pages with document-group bootstrap (A-3).

    docintel ocr compare --a <run>:<system> --b <run>:<system> --dataset kdoc_ko \\
        --metric presence_strict [--profile legacy_full]

Reads saved predictions scored under protocol v0.2 (``pages.v0.2.jsonl`` written by
``docintel ocr rescore --protocol v0.2``, or ``pages.jsonl`` of a v0.2 run). Only pages present
in both runs are compared (the count is reported). The document group of each page comes from
the committed profile manifest.

Every metric is a ratio ``Σ num / Σ den`` with a direction: for ``lower_is_better`` metrics
(CER) a negative difference is an improvement.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from document_intelligence.evaluation.ocr_profiles import drop_sealed_rows, profile_groups
from document_intelligence.evaluation.stats import (
    DEFAULT_BOOT,
    DEFAULT_SEED,
    cluster_sizes,
    paired_group_bootstrap,
)

Extractor = Callable[[dict[str, Any]], tuple[float, float] | None]


def _lines(m: dict[str, Any], num: str, den: str) -> tuple[float, float] | None:
    x = m.get("lines")
    return (x[num], x[den]) if x else None


def _ext(m: dict[str, Any], num: str, den: str) -> tuple[float, float] | None:
    x = m.get("ext", {}).get("lines")
    return (x[num], x[den]) if x else None


def _ws(m: dict[str, Any], which: str) -> tuple[float, float] | None:
    x = m.get("ext", {}).get("lines")
    if not x:
        return None
    return (x["ws_tp"], x["ws_tp"] + (x["ws_fp"] if which == "p" else x["ws_fn"]))


def _pres(m: dict[str, Any], key: str) -> tuple[float, float] | None:
    x = m.get("presence")
    return (x[key], x["total"]) if x else None


def _pres_num(m: dict[str, Any], key: str) -> tuple[float, float] | None:
    x = m.get("ext", {}).get("presence")
    return (x[key], x["numeric_total"]) if x else None


METRICS: dict[str, tuple[Extractor, bool]] = {
    # name: (extractor, lower_is_better)
    "presence_strict": (lambda m: _pres(m, "passed"), False),
    "presence_no_ws": (lambda m: _pres(m, "passed_no_ws"), False),
    "presence_numeric": (lambda m: _pres_num(m, "numeric_passed"), False),
    "aligned_cer": (lambda m: _lines(m, "aligned_ed", "aligned_ref_chars"), True),
    "matched_cer": (lambda m: _lines(m, "matched_ed", "matched_ref_chars"), True),
    "e2e_recall": (lambda m: _lines(m, "e2e_tp", "n_gt"), False),
    "e2e_precision": (lambda m: _lines(m, "e2e_tp", "n_pred"), False),
    "det_recall": (lambda m: _lines(m, "det_tp", "n_gt"), False),
    "det_precision": (lambda m: _lines(m, "det_tp", "n_pred"), False),
    "jamo_cer": (lambda m: _ext(m, "jamo_ed", "jamo_ref"), True),
    "ws_insensitive_cer": (lambda m: _ext(m, "nows_ed", "nows_ref"), True),
    "ws_precision": (lambda m: _ws(m, "p"), False),
    "ws_recall": (lambda m: _ws(m, "r"), False),
    "numeric_exact_match": (lambda m: _ext(m, "num_hit", "num_ref"), False),
    "page_cer": (lambda m: ((m["page_text"]["cer_errors"], m["page_text"]["cer_ref"])
                            if "page_text" in m else None), True),
}


class InputMismatchError(ValueError):
    """The two runs were not measured on the same inputs (image, GT or profile)."""


def _run_profile_sha(spec: str) -> str | None:
    run = Path(spec.rpartition(":")[0]) / "run.json"
    try:
        meta = json.loads(run.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    prof = (meta.get("baseline_meta") or {}).get("profile") or {}
    sha = prof.get("sha256")
    return str(sha) if sha else None


def check_same_inputs(ra: dict[tuple[str, str], dict[str, Any]],
                      rb: dict[tuple[str, str], dict[str, Any]], keys: list[tuple[str, str]],
                      prof_a: str | None, prof_b: str | None) -> dict[str, Any]:
    """Refuse to compare pages whose image or GT hash differs between the runs, or runs made
    from different versions of the same profile. Runs written before rows carried hashes
    (v0.1) are compared but reported as unverified for those fields."""
    bad: list[str] = []
    checked = {"image": 0, "gt": 0}
    for k in keys:
        for f, name in (("image_sha256", "image"), ("gt_sha256", "gt")):
            va, vb = ra[k].get(f), rb[k].get(f)
            if va and vb:
                checked[name] += 1
                if va != vb:
                    bad.append(f"{k[0]}/{k[1]}: {name} hash differs")
    if prof_a and prof_b and prof_a != prof_b:
        bad.append(f"profile manifest differs ({prof_a[:12]} vs {prof_b[:12]})")
    if bad:
        raise InputMismatchError("runs are not on the same inputs: " + "; ".join(bad[:5]))
    return {"pages": len(keys), "image_hash_checked": checked["image"],
            "gt_hash_checked": checked["gt"],
            "profile_sha256_checked": bool(prof_a and prof_b),
            "unverified": checked["image"] < len(keys) or checked["gt"] < len(keys)}


def _load_rows(spec: str, unseal_reason: str | None = None
               ) -> tuple[str, dict[tuple[str, str], dict[str, Any]]]:
    run, _, system = spec.rpartition(":")
    rd = Path(run)
    f = rd / "pages.v0.2.jsonl"
    if not f.is_file():
        f = rd / "pages.jsonl"
    found = []
    with f.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["system"] == system:
                found.append(r)
    kept, _ = drop_sealed_rows(found, unseal_reason)  # Final Blind rows only when unsealed
    return system, {(r["dataset"], r["id"]): r for r in kept}


def compare(a_spec: str, b_spec: str, dataset: str, metric: str, profile: str = "legacy_full",
            *, n_boot: int = DEFAULT_BOOT, seed: int = DEFAULT_SEED,
            unseal_reason: str | None = None) -> dict[str, Any]:
    ext, lower_better = METRICS[metric]
    sa, ra = _load_rows(a_spec, unseal_reason)
    sb, rb = _load_rows(b_spec, unseal_reason)
    groups = profile_groups(profile)
    keys = sorted(k for k in ra.keys() & rb.keys() if k[0] == dataset)
    identity = check_same_inputs(ra, rb, keys, _run_profile_sha(a_spec),
                                 _run_profile_sha(b_spec))
    g, na, da, nb, db = [], [], [], [], []
    skipped = 0
    for k in keys:
        xa, xb = ext(ra[k]["metrics"]), ext(rb[k]["metrics"])
        if xa is None or xb is None or k not in groups:
            skipped += 1
            continue
        g.append(groups[k])
        na.append(xa[0])
        da.append(xa[1])
        nb.append(xb[0])
        db.append(xb[1])
    res = paired_group_bootstrap(g, na, da, nb, db, n_boot=n_boot, seed=seed)
    only_a = sum(1 for k in ra if k[0] == dataset and k not in rb)
    only_b = sum(1 for k in rb if k[0] == dataset and k not in ra)
    improved = None
    if res.get("insufficient_groups") and res.get("diff") is not None:
        res["verdict"] = (f"inconclusive: insufficient groups (n={res['groups']} < "
                          f"{res.get('min_groups')})")
    elif res.get("diff") is not None:
        lo, hi = res["ci"]
        improved = (hi < 0) if lower_better else (lo > 0)
        worse = (lo > 0) if lower_better else (hi < 0)
        res["verdict"] = ("identical" if lo == hi == 0 == res["diff"] else
                          "improved" if improved else "worse" if worse
                          else "inconclusive (CI includes 0)")
    return {"a": sa, "b": sb, "dataset": dataset, "metric": metric,
            "lower_is_better": lower_better, "profile_for_groups": profile,
            "pages_paired": len(g), "pages_only_in_a": only_a, "pages_only_in_b": only_b,
            "pages_skipped": skipped, "clusters": cluster_sizes(g),
            "input_identity": identity, **res}


def diff_runs(run_a: Path, sys_a: str, run_b: Path, sys_b: str | None = None
              ) -> dict[str, Any]:
    """Prediction-level reproducibility of two runs of (nominally) the same system: per
    dataset, pages whose predicted lines (text + quad, rounded to 1e-3 px) are identical,
    pages whose v0.1 metrics are identical, and the largest quad coordinate difference."""
    _, ra = _load_rows(f"{run_a}:{sys_a}")
    _, rb = _load_rows(f"{run_b}:{sys_b or sys_a}")
    out: dict[str, Any] = {}
    for ds in sorted({k[0] for k in ra} & {k[0] for k in rb}):
        keys = sorted(k for k in ra.keys() & rb.keys() if k[0] == ds)
        same_text = same_pred = same_metric = 0
        max_dq = 0.0
        text_diff_pages: list[str] = []
        for k in keys:
            pa, pb = ra[k]["pred"], rb[k]["pred"]
            ta, tb = [p["text"] for p in pa], [p["text"] for p in pb]
            same_text += int(ta == tb)
            if ta != tb:
                text_diff_pages.append(k[1])
            if len(pa) == len(pb):
                dq = max((abs(x - y) for p, q in zip(pa, pb, strict=True)
                          for c, d in zip(p["quad"], q["quad"], strict=True)
                          for x, y in zip(c, d, strict=True)), default=0.0)
                max_dq = max(max_dq, dq)
                same_pred += int(ta == tb and dq < 1e-3)
            ma = {kk: v for kk, v in ra[k]["metrics"].items() if kk != "ext"}
            mb = {kk: v for kk, v in rb[k]["metrics"].items() if kk != "ext"}
            same_metric += int(ma == mb)
        out[ds] = {"pages": len(keys), "same_text": same_text, "same_pred": same_pred,
                   "same_v01_metrics": same_metric, "max_quad_abs_diff_px": max_dq,
                   "text_diff_pages": text_diff_pages[:20]}
    return out


RECEVAL_METRICS: dict[str, tuple[str, str | None, bool]] = {
    # name: (numerator field, denominator field or None = 1 per line, lower_is_better)
    "unstable": ("unstable", None, True),
    "cer": ("ed", "ref", True),
    "jamo_cer": ("jamo_ed", "jamo_ref", True),
    "line_exact": ("exact", None, False),
    "ws_recall": ("ws_tp", "ws_fn+tp", False),
    "ws_precision": ("ws_tp", "ws_fp+tp", False),
}


def _receval_rows(run_dir: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    out = {}
    with (run_dir / "lines.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                out[(r["dataset"], r["page"], int(r["line"]))] = r
    kept, _ = drop_sealed_rows([{"dataset": k[0], "id": k[1], "_k": k} for k in out])
    return {r["_k"]: out[r["_k"]] for r in kept}


def _nd(r: dict[str, Any], num: str, den: str | None) -> tuple[float, float]:
    if den is None:
        return float(r[num]), 1.0
    if den == "ws_fn+tp":
        return float(r["ws_tp"]), float(r["ws_tp"] + r["ws_fn"])
    if den == "ws_fp+tp":
        return float(r["ws_tp"]), float(r["ws_tp"] + r["ws_fp"])
    return float(r[num]), float(r[den])


def compare_receval(run_a: Path, run_b: Path, metric: str, *, datasets: list[str] | None = None,
                    languages: list[str] | None = None, n_boot: int = DEFAULT_BOOT,
                    seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Paired comparison of two GT-crop runs line by line (same GT lines, same jitter grid);
    the resampling unit is the document group stored with each line (jitter variants of a line
    are already folded into that line's indicator, approval §6)."""
    num, den, lower_better = RECEVAL_METRICS[metric]
    ra, rb = _receval_rows(run_a), _receval_rows(run_b)
    keys = sorted(k for k in ra.keys() & rb.keys()
                  if (datasets is None or k[0] in datasets)
                  and (languages is None or ra[k]["language"] in languages))
    if any(ra[k]["gt"] != rb[k]["gt"] for k in keys):
        raise InputMismatchError("GT lines differ between the two receval runs")
    g, na, da, nb, db = [], [], [], [], []
    for k in keys:
        a = _nd(ra[k], num, den)
        b = _nd(rb[k], num, den)
        g.append(ra[k]["group"])
        na.append(a[0])
        da.append(a[1])
        nb.append(b[0])
        db.append(b[1])
    res = paired_group_bootstrap(g, na, da, nb, db, n_boot=n_boot, seed=seed)
    if res.get("a"):
        res["relative_change"] = res["diff"] / res["a"]
    lo, hi = res.get("ci", [None, None])
    if res.get("insufficient_groups"):
        res["verdict"] = "inconclusive: insufficient groups"
    elif lo is not None and hi is not None:
        better = hi < 0 if lower_better else lo > 0
        worse = lo > 0 if lower_better else hi < 0
        res["verdict"] = "improved" if better else "worse" if worse else "inconclusive"
    return {"metric": metric, "lines": len(keys), "lower_is_better": lower_better,
            "clusters": cluster_sizes(g), **res}
