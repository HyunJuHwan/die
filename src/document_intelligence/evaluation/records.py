"""Multi-model evaluation records and DocRouter label derivation (design for Phase 3).

The same region is processed by several models; each run produces one ``RegionEvalRecord``.
Labels for a future learned router are derived ONLY from records that have ground truth:
the cheapest model whose quality meets the threshold. Cross-model agreement is never used
as a stand-in for accuracy.

Routing-training data and final evaluation data are separated by document id (``split``).
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Split = Literal["routing_train", "routing_val", "final_eval", "tuning"]


class RegionEvalRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True, protected_namespaces=())

    document_id: str
    page_id: int
    region_id: str
    split: Split
    input_features: dict[str, float | int | str | bool | None] = Field(default_factory=dict)
    language: str | None = None
    script: str | None = None
    region_type: str | None = None
    image_quality: float | None = None
    model_id: str
    model_revision: str | None = None
    model_config_: dict[str, Any] = Field(default_factory=dict, alias="model_config")
    execution_provider: str | None = None
    output: str | None = None
    ground_truth: str | None = None
    quality_metrics: dict[str, float] = Field(default_factory=dict)  # e.g. {"cer": 0.03}
    raw_confidence: float | None = None
    calibrated_confidence: float | None = None
    latency_ms: float | None = None
    peak_ram_mb: float | None = None
    peak_vram_mb: float | None = None
    failure_status: Literal["ok", "error", "timeout", "oom", "unsupported"] = "ok"
    retry_count: int = 0


def assign_split(document_id: str, *, final_eval_ratio: float = 0.3,
                 val_ratio: float = 0.1, salt: str = "docrouter-v1") -> Split:
    """Deterministic document-level split (all regions of a document share a split)."""
    h = int(hashlib.sha256(f"{salt}:{document_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < final_eval_ratio:
        return "final_eval"
    if h < final_eval_ratio + val_ratio:
        return "routing_val"
    return "routing_train"


class RouterLabel(BaseModel):
    document_id: str
    page_id: int
    region_id: str
    best_model_id: str | None  # None: no model met the quality bar
    reason: str
    candidates: dict[str, dict[str, float | str | None]]


def derive_router_labels(
    records: Iterable[RegionEvalRecord],
    *,
    quality_metric: str = "cer",
    max_error: float = 0.05,
    cost_weights: dict[str, float] | None = None,
    splits: tuple[Split, ...] = ("routing_train", "routing_val"),
) -> list[RouterLabel]:
    """Label = argmin cost subject to quality (error metric <= max_error).

    cost = w_latency * latency_ms + w_vram * peak_vram_mb (+ failures are infeasible).
    Records without ground truth / without the metric are excluded (not guessed).
    ``final_eval`` records are never used for labels.
    """
    w = {"latency_ms": 1.0, "peak_vram_mb": 0.0, **(cost_weights or {})}
    groups: dict[tuple[str, int, str], list[RegionEvalRecord]] = defaultdict(list)
    for r in records:
        if r.split not in splits:
            continue
        groups[(r.document_id, r.page_id, r.region_id)].append(r)

    labels: list[RouterLabel] = []
    for (doc, page, reg), recs in sorted(groups.items()):
        cands: dict[str, dict[str, float | str | None]] = {}
        feasible: list[tuple[float, str]] = []
        for r in recs:
            err = r.quality_metrics.get(quality_metric)
            info: dict[str, float | str | None] = {
                quality_metric: err, "latency_ms": r.latency_ms,
                "peak_vram_mb": r.peak_vram_mb, "failure": r.failure_status,
            }
            cands[r.model_id] = info
            if r.ground_truth is None or err is None or r.failure_status != "ok":
                continue
            if err <= max_error:
                cost = w["latency_ms"] * (r.latency_ms or 0.0) + w["peak_vram_mb"] * (
                    r.peak_vram_mb or 0.0)
                feasible.append((cost, r.model_id))
        if not any(r.ground_truth is not None for r in recs):
            continue  # no ground truth -> no label
        if feasible:
            cost, best = min(feasible)
            labels.append(RouterLabel(document_id=doc, page_id=page, region_id=reg,
                                      best_model_id=best,
                                      reason=f"cheapest with {quality_metric}<={max_error} "
                                             f"(cost {cost:.1f})", candidates=cands))
        else:
            labels.append(RouterLabel(document_id=doc, page_id=page, region_id=reg,
                                      best_model_id=None,
                                      reason=f"no model met {quality_metric}<={max_error}",
                                      candidates=cands))
    return labels


def write_jsonl(records: Iterable[BaseModel], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r.model_dump(mode="json", by_alias=True), ensure_ascii=False))
            fh.write("\n")
            n += 1
    return n
