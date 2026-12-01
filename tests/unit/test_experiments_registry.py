"""A-6: experiment registry has the 14 required fields + pre-registered criteria."""

from __future__ import annotations

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

from document_intelligence.evaluation.experiments import (  # noqa: E402
    REGISTRY,
    load_registry,
    table,
    validate,
)


def test_committed_registry_is_valid() -> None:
    reg = load_registry(REGISTRY)
    assert validate(reg) == []
    ids = {e["id"] for e in reg["experiments"]}
    assert {f"EXP-{i:03d}" for i in range(1, 12)} <= ids
    assert "| EXP-003 |" in table(reg)


def test_validate_flags_missing_fields_status_and_done_with_pending(tmp_path: Path) -> None:
    (tmp_path / "EXP-1-x").mkdir()
    (tmp_path / "EXP-1-x" / "README.md").write_text("x", encoding="utf-8")
    reg = {"common": {}, "experiments": [
        {"id": "EXP-1", "dir": "EXP-1-x", "status": "adopted", "kind": ["accuracy"],
         "hypothesis": "h", "references": ["r"], "configuration": "pending"},
        {"id": "EXP-1", "dir": "nope", "status": "maybe", "kind": ["magic"]}]}
    probs = validate(reg, tmp_path)
    assert any("missing baseline_commit" in p for p in probs)
    assert any("status adopted but configuration is still pending" in p for p in probs)
    assert any("duplicate id" in p for p in probs)
    assert any("status 'maybe'" in p for p in probs)
    assert any("unknown kind" in p for p in probs)
    assert any("directory 'nope' missing" in p for p in probs)
