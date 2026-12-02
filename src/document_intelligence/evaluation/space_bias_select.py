"""EXP-004 space-bias selection on GT-crop tuning runs (pre-registered rule, R-013 §6.1).

Registered data rules (experiments/registry.yaml EXP-004 ``preregistration_v2.data_rules``):

* ``beta_ko`` is chosen ONLY on smoke tuning lines of Korean / mixed documents (synthetic);
  within those, the lines whose GT contains Hangul — the lines the Korean branch of the
  script-conditional bias applies to (:func:`charset.contains_hangul`, jamo included);
* ``beta_lat`` ONLY on DocLayNet v0.2 tuning + smoke **en** lines. Korean / mixed smoke lines
  without Hangul are *not* part of it (review D8-2: the first selection script used "smoke line
  without Hangul" and mixed 52 ko/mixed lines into the Latin cohort);
* KDoc is never used (it has no line boxes and is excluded by the owner decision of 2026-12-01).

Criterion: position-based whitespace F1; ties -> smaller |beta|.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from document_intelligence.ocr.charset import contains_hangul

KO_DATASETS = {"smoke"}
KO_LANGUAGES = {"ko", "mixed"}
LAT_SOURCES = {("doclaynet_en_v02", None), ("smoke", "en")}


def cohort(rows: Iterable[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    """Lines of a receval ``lines.jsonl`` that belong to the registered selection cohort."""
    if kind == "ko":
        return [r for r in rows if r["dataset"] in KO_DATASETS
                and r.get("language") in KO_LANGUAGES and contains_hangul(r["gt"])]
    if kind == "lat":
        return [r for r in rows if (r["dataset"], None) in LAT_SOURCES
                or (r["dataset"], r.get("language")) in LAT_SOURCES]
    raise ValueError(kind)


def stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(r["ws_tp"] for r in rows)
    fp = sum(r["ws_fp"] for r in rows)
    fn = sum(r["ws_fn"] for r in rows)
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
    return {"lines": len(rows), "ws_p": p, "ws_r": rc, "ws_f1": f1,
            "cer": sum(r["ed"] for r in rows) / max(1, sum(r["ref"] for r in rows)),
            "exact": sum(r["exact"] for r in rows) / max(1, len(rows)),
            # greedy (unbiased) exact -> final wrong / greedy wrong -> final exact
            "false_corrections": sum(1 for r in rows if r.get("greedy_exact") and not r["exact"]),
            "fixed": sum(1 for r in rows if not r.get("greedy_exact") and r["exact"])}


def _best(rows: list[dict[str, Any]], kind: str) -> float:
    def key(t: dict[str, Any]) -> tuple[float, float]:
        return (round(float(t[kind]["ws_f1"]), 6), -abs(float(t["beta"])))

    return float(max(rows, key=key)["beta"])


def select(runs: dict[float, Path]) -> dict[str, Any]:
    """``runs``: beta -> receval run directory (same profile, jitter, batch). Returns the table
    and the selected beta per script by the registered rule."""
    table: dict[str, Any] = {}
    for beta, run in sorted(runs.items()):
        rows = [json.loads(x) for x in (run / "lines.jsonl").read_text(encoding="utf-8")
                .splitlines() if x.strip()]
        table[f"{beta:+.2f}"] = {"beta": beta, "run": run.name,
                                 "ko": stats(cohort(rows, "ko")),
                                 "lat": stats(cohort(rows, "lat"))}
    selected = {kind: _best(list(table.values()), kind) for kind in ("ko", "lat")}
    return {"rule": "max ws F1, ties -> smaller |beta|", "table": table, "selected": selected}
