"""Measurement lock (A-5): at most one benchmark / profiling run at a time on this machine.

Timing runs must not overlap (CPU and GPU measurements compete for cores, memory bandwidth and
the GPU). Every ``ocr bench`` / ``ocr profile`` run holds an exclusive lock file created with
``O_CREAT | O_EXCL`` (atomic on NTFS and POSIX). The file records pid, host, start time and
purpose.

Stale locks: a lock whose process no longer exists on this host, or that is older than
``max_age_s``, is broken; the broken lock's content is appended to ``lock_history.jsonl`` so
an abnormal termination stays visible. Tests, builds and other benchmarks are a human rule
(they cannot be locked from here) — ``status()`` lets a script check before it starts.
"""

from __future__ import annotations

import json
import os
import socket
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from document_intelligence.evaluation.datasets import REPO_ROOT

LOCK_DIR = REPO_ROOT / "evaluation" / "reports" / "raw"
LOCK_NAME = ".measure.lock"
MAX_AGE_S = 12 * 3600


class MeasurementLockError(RuntimeError):
    pass


def _pid_alive(pid: int) -> bool:
    try:
        import psutil

        return bool(psutil.pid_exists(pid))
    except ImportError:
        pass
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        try:
            code = wintypes.DWORD()
            if not k32.GetExitCodeProcess(h, ctypes.byref(code)):
                return True  # cannot tell: treat as alive (never break a live lock)
            return code.value == 259  # STILL_ACTIVE (a terminated process can still be opened)
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def read_lock(lock_dir: Path | None = None) -> dict[str, Any] | None:
    p = (lock_dir or LOCK_DIR) / LOCK_NAME
    try:
        data: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
        return data
    except FileNotFoundError:
        return None
    except (json.JSONDecodeError, OSError):
        return {"corrupt": True}


def is_stale(info: dict[str, Any], max_age_s: float = MAX_AGE_S) -> str | None:
    if info.get("corrupt"):
        return "corrupt lock file"
    if time.time() - float(info.get("started_ts", 0)) > max_age_s:
        return "older than max age"
    if info.get("host") == socket.gethostname() and not _pid_alive(int(info.get("pid", -1))):
        return "owner process is gone"
    return None


def status(lock_dir: Path | None = None) -> dict[str, Any]:
    info = read_lock(lock_dir)
    if info is None:
        return {"locked": False}
    return {"locked": True, "stale": is_stale(info), **info}


def _break(lock_dir: Path, info: dict[str, Any], reason: str) -> None:
    rec = {"broken_at": datetime.now(UTC).isoformat(timespec="seconds"), "reason": reason,
           "lock": info}
    with (lock_dir / "lock_history.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    (lock_dir / LOCK_NAME).unlink(missing_ok=True)


@contextmanager
def measurement_lock(purpose: str, lock_dir: Path | None = None, *,
                     max_age_s: float = MAX_AGE_S) -> Iterator[dict[str, Any]]:
    lock_dir = lock_dir or LOCK_DIR
    lock_dir.mkdir(parents=True, exist_ok=True)
    p = lock_dir / LOCK_NAME
    info = {"pid": os.getpid(), "host": socket.gethostname(), "purpose": purpose,
            "started": datetime.now(UTC).isoformat(timespec="seconds"),
            "started_ts": time.time()}
    for _ in range(2):
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            cur: dict[str, Any] = read_lock(lock_dir) or {}
            why = is_stale(cur, max_age_s)
            if why is None:
                raise MeasurementLockError(
                    f"another measurement is running (pid {cur.get('pid')}, "
                    f"{cur.get('purpose')}, since {cur.get('started')})") from None
            _break(lock_dir, cur, why)
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(info))
        break
    else:  # pragma: no cover - lost a race twice
        raise MeasurementLockError("could not acquire the measurement lock")
    try:
        yield info
    finally:
        held = read_lock(lock_dir)
        mine = held and held.get("pid") == info["pid"]
        if mine and held and held.get("started_ts") == info["started_ts"]:
            p.unlink(missing_ok=True)
