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

from document_intelligence.evaluation.ocr_profiles import profile_groups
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


def _load_rows(spec: str) -> tuple[str, dict[tuple[str, str], dict[str, Any]]]:
    run, _, system = spec.rpartition(":")
    rd = Path(run)
    f = rd / "pages.v0.2.jsonl"
    if not f.is_file():
        f = rd / "pages.jsonl"
    rows = {}
    with f.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["system"] == system:
                rows[(r["dataset"], r["id"])] = r
    return system, rows


def compare(a_spec: str, b_spec: str, dataset: str, metric: str, profile: str = "legacy_full",
            *, n_boot: int = DEFAULT_BOOT, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    ext, lower_better = METRICS[metric]
    sa, ra = _load_rows(a_spec)
    sb, rb = _load_rows(b_spec)
    groups = profile_groups(profile)
    keys = sorted(k for k in ra.keys() & rb.keys() if k[0] == dataset)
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
    if res.get("diff") is not None:
        lo, hi = res["ci"]
        improved = (hi < 0) if lower_better else (lo > 0)
        worse = (lo > 0) if lower_better else (hi < 0)
        res["verdict"] = ("identical" if lo == hi == 0 == res["diff"] else
                          "improved" if improved else "worse" if worse
                          else "inconclusive (CI includes 0)")
    return {"a": sa, "b": sb, "dataset": dataset, "metric": metric,
            "lower_is_better": lower_better, "profile_for_groups": profile,
            "pages_paired": len(g), "pages_only_in_a": only_a, "pages_only_in_b": only_b,
            "pages_skipped": skipped, "clusters": cluster_sizes(g), **res}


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
