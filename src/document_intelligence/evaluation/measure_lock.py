"""Measurement lock (A-5): at most one benchmark / profiling run at a time on this machine.

Timing runs must not overlap (CPU and GPU measurements compete for cores, memory bandwidth and
the GPU). Every ``ocr bench`` / ``ocr profile`` run holds an exclusive lock file. The file
records pid, host, start time and purpose.

Creation is atomic *with its content* (review H6): the record is written to a private temp
file which is then hard-linked to the lock name (``os.link`` fails if the name exists, on NTFS
and POSIX). A contender therefore never sees an empty or half-written lock; a lock file that
cannot be parsed is only treated as stale once it is older than ``CORRUPT_GRACE_S``.

Stale locks: a lock whose process no longer exists on this host, or that is older than
``max_age_s``, is broken; the broken lock's content is appended to ``lock_history.jsonl`` so
an abnormal termination stays visible. Breaking is serialised by a second, short-lived
"breaker" lock and the contender re-reads the lock under it: if the lock was replaced in the
meantime (another process already took over), nothing is broken. So two contenders that judge
the same stale lock can never both end up holding the lock. Tests, builds and other
benchmarks are a human rule (they cannot be locked from here) — ``status()`` lets a script
check before it starts.
"""

from __future__ import annotations

import json
import os
import socket
import threading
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
CORRUPT_GRACE_S = 10.0
BREAKER_STALE_S = 30.0
ACQUIRE_ATTEMPTS = 20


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
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        try:
            mtime = p.stat().st_mtime
        except OSError:
            mtime = time.time()
        return {"corrupt": True, "mtime": mtime}


def is_stale(info: dict[str, Any], max_age_s: float = MAX_AGE_S) -> str | None:
    if info.get("corrupt"):
        # never break a lock that may still be in the middle of being written
        if time.time() - float(info.get("mtime", time.time())) > CORRUPT_GRACE_S:
            return "corrupt lock file"
        return None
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


def _create_exclusive(path: Path, record: dict[str, Any]) -> bool:
    """Create ``path`` holding ``record`` atomically; False if the name already exists."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}."
                         f"{time.time_ns()}.tmp")
    tmp.write_text(json.dumps(record), encoding="utf-8")
    try:
        os.link(tmp, path)
        return True
    except FileExistsError:
        return False
    finally:
        tmp.unlink(missing_ok=True)


def _same_lock(a: dict[str, Any], b: dict[str, Any]) -> bool:
    keys = ("corrupt", "mtime") if a.get("corrupt") or b.get("corrupt") else (
        "pid", "host", "started_ts", "purpose", "token")
    return all(a.get(k) == b.get(k) for k in keys)


def _try_takeover(lock_dir: Path, judged: dict[str, Any], max_age_s: float) -> bool:
    """Break the stale lock ``judged`` if, under the breaker lock, it is still the same lock
    and still stale. Returns True when the lock name is free afterwards."""
    breaker = lock_dir / f"{LOCK_NAME}.break"
    if not _create_exclusive(breaker, {"pid": os.getpid(), "ts": time.time()}):
        try:  # a breaker left behind by a crashed contender
            if time.time() - breaker.stat().st_mtime > BREAKER_STALE_S:
                breaker.unlink(missing_ok=True)
        except FileNotFoundError:
            pass
        return False
    try:
        cur = read_lock(lock_dir)
        if cur is None:
            return True
        if not _same_lock(cur, judged):
            return False  # replaced meanwhile (somebody else took over): re-evaluate
        why = is_stale(cur, max_age_s)
        if why is None:
            return False
        _break(lock_dir, cur, why)
        return True
    finally:
        breaker.unlink(missing_ok=True)


@contextmanager
def measurement_lock(purpose: str, lock_dir: Path | None = None, *,
                     max_age_s: float = MAX_AGE_S) -> Iterator[dict[str, Any]]:
    lock_dir = lock_dir or LOCK_DIR
    lock_dir.mkdir(parents=True, exist_ok=True)
    p = lock_dir / LOCK_NAME
    info = {"pid": os.getpid(), "host": socket.gethostname(), "purpose": purpose,
            "started": datetime.now(UTC).isoformat(timespec="seconds"),
            "started_ts": time.time(), "token": f"{os.getpid()}-{time.time_ns()}"}
    for _ in range(ACQUIRE_ATTEMPTS):
        if _create_exclusive(p, info):
            break
        cur = read_lock(lock_dir)
        if cur is None:
            continue  # released between our attempt and the read
        if is_stale(cur, max_age_s) is None:
            raise MeasurementLockError(
                f"another measurement is running (pid {cur.get('pid')}, "
                f"{cur.get('purpose')}, since {cur.get('started')})")
        _try_takeover(lock_dir, cur, max_age_s)
        time.sleep(0.05)
    else:
        raise MeasurementLockError("could not acquire the measurement lock (contended)")
    try:
        yield info
    finally:
        held = read_lock(lock_dir)
        if held and held.get("token") == info["token"]:
            p.unlink(missing_ok=True)
