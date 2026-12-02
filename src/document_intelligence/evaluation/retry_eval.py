"""EXP-011 analysis: fixed / false corrections of a retry system against the default system in
the same benchmark run (KDoc presence tests and GT-matched lines), retry statistics and the
paired extra page time. Reads ``pages.jsonl`` only; prints no document text.
"""

from __future__ import annotations

import contextlib
import json
import statistics as st
from pathlib import Path
from typing import Any


def _rows(run: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (run / "pages.jsonl").read_text(encoding="utf-8").splitlines()
            if x.strip()]


def _by_page(rows: list[dict[str, Any]], system: str) -> dict[tuple[str, str], dict[str, Any]]:
    return {(r["dataset"], r["id"]): r for r in rows if r["system"] == system}


def test_changes(base: dict[tuple[str, str], dict[str, Any]],
                 cand: dict[tuple[str, str], dict[str, Any]]) -> dict[str, int]:
    """KDoc strict presence tests: fail->pass (fixed) and pass->fail (broken)."""
    fixed = broken = total = 0
    for k, b in base.items():
        tb = ((b.get("metrics") or {}).get("ext") or {}).get("presence", {}).get("tests")
        c = cand.get(k)
        if not tb or c is None:
            continue
        tc = c["metrics"]["ext"]["presence"]["tests"]
        for x, y in zip(tb, tc, strict=True):
            total += 1
            fixed += int(not x[0] and y[0])
            broken += int(x[0] and not y[0])
    return {"tests": total, "fixed": fixed, "broken": broken}


def line_changes(base: dict[tuple[str, str], dict[str, Any]],
                 cand: dict[tuple[str, str], dict[str, Any]], samples: dict[str, Any]
                 ) -> dict[str, int]:
    """GT-matched lines (datasets with line GT): correct->wrong (false correction) and
    wrong->correct (fixed), matching each system's lines to the GT at IoU 0.5."""
    from document_intelligence.evaluation.metrics.ocr import (
        GTLineBox,
        PredLineBox,
        match,
        norm_text,
    )

    fixed = broken = lines = 0
    for k, b in base.items():
        s = samples.get(k[1])
        c = cand.get(k)
        if s is None or c is None or not s.gt_lines:
            continue
        gts = [g for g in s.gt_lines if not g.get("ignore") and norm_text(g["text"])]
        gt = [GTLineBox(g["quad"], g["text"], g.get("axis_aligned", True)) for g in gts]

        def correct(row: dict[str, Any], gt: list[GTLineBox] = gt) -> dict[int, bool]:
            pred = [PredLineBox(p["quad"], p["text"]) for p in row["pred"]]
            return {i: norm_text(pred[j].text) == norm_text(gt[i].text)
                    for i, j, _ in match(gt, pred, 0.5)}

        cb, cc = correct(b), correct(c)
        for i in cb.keys() & cc.keys():
            lines += 1
            fixed += int(not cb[i] and cc[i])
            broken += int(cb[i] and not cc[i])
    return {"matched_lines": lines, "fixed": fixed, "broken": broken}


def retry_stats(cand: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    n = tried = replaced = uncertain = same = 0
    by: dict[str, int] = {}
    for r in cand.values():
        for p in r["pred"]:
            n += 1
            f = p.get("flags") or []
            tried += int("retry_tried" in f)
            uncertain += int("uncertain" in f)
            same += int("retry_same_text" in f)
            for x in f:
                if x.startswith("retry_replaced:"):
                    replaced += 1
                    by[x.split(":", 1)[1]] = by.get(x.split(":", 1)[1], 0) + 1
    return {"lines": n, "retried": tried, "replaced": replaced, "same_text": same,
            "uncertain": uncertain, "by_variant": by,
            "retried_ratio": tried / n if n else None,
            "uncertain_ratio": uncertain / n if n else None}


def paired_time(base: dict[tuple[str, str], dict[str, Any]],
                cand: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    ks = [k for k in base.keys() & cand.keys() if base[k]["latency_ms"] and cand[k]["latency_ms"]]
    rel = [st.median(cand[k]["latency_ms"]) / st.median(base[k]["latency_ms"]) - 1 for k in ks]
    pa = [st.median(base[k]["latency_ms"]) for k in ks]
    pb = [st.median(cand[k]["latency_ms"]) for k in ks]
    return {"pages": len(ks), "paired_median_rel": st.median(rel) if rel else None,
            "p50_rel": (st.median(pb) / st.median(pa) - 1) if ks else None,
            "retry_ms_mean": st.mean(cand[k]["stages_ms"].get("retry", 0.0) for k in ks)
            if ks else None}


def analyse(run: Path, base_system: str, systems: list[str] | None = None) -> dict[str, Any]:
    from document_intelligence.evaluation.ocr_data import load_samples

    rows = _rows(run)
    base = _by_page(rows, base_system)
    samples: dict[str, Any] = {}
    for ds in {k[0] for k in base}:
        with contextlib.suppress(FileNotFoundError):  # dataset not built: no line GT
            samples.update({s.id: s for s in load_samples(ds)})
    out: dict[str, Any] = {}
    for sname in systems or sorted({r["system"] for r in rows} - {base_system}):
        cand = _by_page(rows, sname)
        out[sname] = {"tests": test_changes(base, cand),
                      "lines": line_changes(base, cand, samples),
                      "retry": retry_stats(cand), "time": paired_time(base, cand)}
    return out
