"""Review (Codex re-check, Item #16): a prediction-cache hit must restore the raw text fields
(``text_greedy`` raw unbiased greedy, ``text_raw`` raw final) stored with the page, not only
quad / text / score (approval §5: raw, final and normalised text are kept separately)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


def test_cache_hit_keeps_raw_text_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from document_intelligence.evaluation import ocr_bench as ob
    from document_intelligence.evaluation import ocr_profiles as op

    system = object.__new__(ob.DocOCRSystem)
    system.name = "dococr-test"
    system.languages = frozenset({"ko"})
    system.load = lambda: 0.0  # type: ignore[method-assign]
    system.describe = lambda: {"system": "DocOCR"}  # type: ignore[method-assign]
    monkeypatch.setattr(ob, "resolve_system", lambda name: system)
    img = tmp_path / "page.png"
    img.write_bytes(b"not really an image")
    monkeypatch.setattr(ob, "sample_image_path", lambda s: img)
    monkeypatch.setattr(op, "gt_sha256", lambda s: "gt")
    seen: list[Any] = []

    def fake_score(s: Any, run: Any, protocol: str = "v0.2") -> dict[str, Any]:
        seen.append(run)
        return {}

    monkeypatch.setattr(ob, "score_sample", fake_score)
    stored = [{"quad": [[0, 0], [10, 0], [10, 5], [0, 5]], "text": "가 나", "score": 0.9,
               "text_greedy": "가나 ", "text_raw": " 가　나 "},
              {"quad": [[0, 9], [10, 9], [10, 14], [0, 14]], "text": "abc", "score": 0.8}]

    class FakeCache:
        hits = misses = 0

        def get(self, key: str) -> dict[str, Any] | None:
            return {"pred": stored}

        def put(self, *a: Any, **k: Any) -> None:  # pragma: no cover - cached rows only
            raise AssertionError("cached rows must not be written back")

    fh = io.StringIO()
    meta: dict[str, Any] = {"systems": {}, "environment": {"packages": {}}}
    sample = SimpleNamespace(id="p1", language="ko", kind="k")
    ob._run_system("dococr-test", {"ds": [sample]}, set(), meta, fh, tmp_path, "rid", 1, 0,
                   "v0.2", True, FakeCache(), {}, lambda m: None, lambda a, b: "key",
                   lambda fp: "fp", lambda d, p, c: {})
    row = json.loads(fh.getvalue().splitlines()[0])
    assert row["cached"] is True
    assert row["pred"][0]["text_greedy"] == "가나 "
    assert row["pred"][0]["text_raw"] == " 가　나 "
    assert "text_greedy" not in row["pred"][1] and "text_raw" not in row["pred"][1]
    assert seen[0].lines[0].text_greedy == "가나 " and seen[0].lines[0].text_raw == " 가　나 "
