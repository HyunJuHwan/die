"""Experiment registry (A-6): ``experiments/registry.yaml`` validation and listing.

Each experiment records the 14 fields of requirement §9 (``REQUIRED``) plus the
pre-registered ``primary_metric`` / ``acceptance`` and the opening history of held-out data.
Parsing needs PyYAML (ML env ``vision`` extra); the core env reports that clearly instead of
guessing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from document_intelligence.evaluation.datasets import REPO_ROOT

REGISTRY = REPO_ROOT / "experiments" / "registry.yaml"
STATUSES = {"planned", "in_progress", "adopted", "optional", "rejected", "inconclusive",
            "deferred", "blocked"}
KINDS = {"accuracy", "runtime", "memory", "parity", "calibration", "retry"}
# requirement §9 (14 fields); baseline_commit / model / dataset / hardware / runtime may come
# from the registry's ``common`` block
REQUIRED = ("id", "hypothesis", "references", "baseline_commit", "model_revision",
            "dataset_revision", "hardware", "runtime", "configuration", "metrics", "result",
            "failure_analysis", "adoption_decision", "reproduction_command")
PRE_REGISTERED = ("primary_metric", "acceptance")
DONE = {"adopted", "optional", "rejected", "inconclusive"}


def load_registry(path: Path = REGISTRY) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as e:  # pragma: no cover - core env
        raise RuntimeError("PyYAML is needed (ML env: .venv-ml)") from e
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data


def effective(exp: dict[str, Any], common: dict[str, Any]) -> dict[str, Any]:
    return {**{k: v for k, v in common.items() if k in REQUIRED}, **exp}


def validate(reg: dict[str, Any], root: Path | None = None) -> list[str]:
    root = root or REPO_ROOT / "experiments"
    problems: list[str] = []
    common = reg.get("common", {})
    seen: set[str] = set()
    for raw in reg.get("experiments", []):
        e = effective(raw, common)
        eid = str(e.get("id", "?"))
        if eid in seen:
            problems.append(f"{eid}: duplicate id")
        seen.add(eid)
        for k in (*REQUIRED, *PRE_REGISTERED):
            if e.get(k) in (None, "", []):
                problems.append(f"{eid}: missing {k}")
        st = e.get("status")
        if st not in STATUSES:
            problems.append(f"{eid}: status {st!r} not in {sorted(STATUSES)}")
        kinds = e.get("kind") or []
        if not set(kinds) <= KINDS:
            problems.append(f"{eid}: unknown kind {sorted(set(kinds) - KINDS)}")
        if st in DONE:
            for k in ("configuration", "metrics", "result", "adoption_decision",
                      "reproduction_command"):
                if e.get(k) == "pending":
                    problems.append(f"{eid}: status {st} but {k} is still pending")
        d = e.get("dir")
        if not d or not (root / str(d)).is_dir():
            problems.append(f"{eid}: directory {d!r} missing")
        elif not (root / str(d) / "README.md").is_file():
            problems.append(f"{eid}: {d}/README.md missing")
    return problems


def table(reg: dict[str, Any]) -> str:
    rows = ["| ID | 실험 | 단계 | 우선순위 | 상태 | 주 지표(사전 등록) |",
            "|---|---|---|---|---|---|"]
    for e in sorted(reg.get("experiments", []), key=lambda x: (x.get("priority", 99),
                                                               x.get("id"))):
        rows.append(f"| {e['id']} | {e.get('title', '')} | {e.get('stage', '')} | "
                    f"{e.get('priority', '')} | {e.get('status', '')} | "
                    f"{e.get('primary_metric', '')} |")
    return "\n".join(rows) + "\n"
