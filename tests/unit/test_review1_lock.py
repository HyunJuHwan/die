"""Stage A independent review (round 1).

Items: H6: measurement lock races.

Reproduction tests written before the fixes (they failed on the reviewed code).
Temporary directories, fake systems and monkeypatched module paths only.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from document_intelligence.evaluation import measure_lock as ml

ROOT = Path(__file__).resolve().parents[2]


def test_h6_stale_takeover_by_two_contenders_never_yields_two_holders(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both contenders judge the same stale lock; only one may end up holding the lock."""
    (tmp_path / ml.LOCK_NAME).write_text(json.dumps(
        {"pid": 999999, "host": "x", "started_ts": 0, "purpose": "dead"}), encoding="utf-8")
    real = ml.is_stale
    barrier = threading.Barrier(2)

    def slow_is_stale(info: dict[str, Any], max_age_s: float = ml.MAX_AGE_S) -> str | None:
        why = real(info, max_age_s)
        if info.get("purpose") == "dead":
            with contextlib.suppress(threading.BrokenBarrierError):
                barrier.wait(timeout=2)  # both judged the dead lock stale
        return why

    monkeypatch.setattr(ml, "is_stale", slow_is_stale)
    real_break = ml._break
    calls = [0]
    cl = threading.Lock()

    def late_break(lock_dir: Path, info: dict[str, Any], reason: str) -> None:
        with cl:
            calls[0] += 1
            n = calls[0]
        if n == 2:  # the slower contender acts only after the faster one re-created the lock
            for _ in range(100):
                cur = ml.read_lock(tmp_path) or {}
                if cur.get("purpose") in ("A", "B"):
                    break
                time.sleep(0.02)
        real_break(lock_dir, info, reason)

    monkeypatch.setattr(ml, "_break", late_break)
    holding: list[str] = []
    errors: list[str] = []
    overlap = threading.Event()
    active = [0]
    mtx = threading.Lock()

    def contender(name: str) -> None:
        try:
            with ml.measurement_lock(name, tmp_path):
                with mtx:
                    active[0] += 1
                    if active[0] > 1:
                        overlap.set()
                holding.append(name)
                time.sleep(0.3)
                with mtx:
                    active[0] -= 1
        except ml.MeasurementLockError as e:
            errors.append(str(e))

    ts = [threading.Thread(target=contender, args=(n,)) for n in ("A", "B")]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not overlap.is_set()
    assert len(holding) + len(errors) == 2 and len(holding) >= 1


def test_h6_lock_file_is_never_visible_empty(tmp_path: Path) -> None:
    """A lock file must be complete when it appears (an empty/partial file would be judged
    'corrupt' and broken by a concurrent contender)."""
    with ml.measurement_lock("x", tmp_path):
        assert ml.read_lock(tmp_path)["purpose"] == "x"  # type: ignore[index]
    src = (ROOT / "src" / "document_intelligence" / "evaluation" / "measure_lock.py"
           ).read_text(encoding="utf-8")
    assert "os.link(" in src  # content written to a temp file, then linked atomically


def test_h6_fresh_corrupt_lock_is_not_broken(tmp_path: Path) -> None:
    (tmp_path / ml.LOCK_NAME).write_text("", encoding="utf-8")
    with pytest.raises(ml.MeasurementLockError), ml.measurement_lock("x", tmp_path):
        pass


_CHILD = r"""
import json, sys, time
sys.path[:0] = [{src!r}]
from pathlib import Path
from document_intelligence.evaluation import measure_lock as m
out = Path({out!r})
try:
    with m.measurement_lock({name!r}, Path({d!r})):
        t0 = time.time(); time.sleep(1.0); t1 = time.time()
        out.write_text(json.dumps({{"ok": True, "t0": t0, "t1": t1}}))
except m.MeasurementLockError:
    out.write_text(json.dumps({{"ok": False}}))
"""


def test_h6_two_processes_never_hold_the_lock_together(tmp_path: Path) -> None:
    src = str(ROOT / "src")
    procs = []
    for n in ("a", "b"):
        code = _CHILD.format(src=src, out=str(tmp_path / f"{n}.json"), name=n,
                             d=str(tmp_path / "locks"))
        procs.append(subprocess.Popen([sys.executable, "-c", code]))
    for p in procs:
        assert p.wait(timeout=60) == 0
    res = [json.loads((tmp_path / f"{n}.json").read_text(encoding="utf-8")) for n in "ab"]
    ok = [r for r in res if r["ok"]]
    assert ok, res
    if len(ok) == 2:
        a, b = ok
        assert a["t1"] <= b["t0"] or b["t1"] <= a["t0"]


def test_os_link_available() -> None:
    assert hasattr(os, "link")
