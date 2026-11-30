"""Run untrusted-input parsing in a separate process with a timeout.

A parser crash (e.g. a malicious PDF triggering a native bug) or a hang kills only the child.
Memory limits per process are not yet enforced on Windows (Job Objects) — see SECURITY.md.
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import time
from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")


class IsolationTimeoutError(TimeoutError):
    pass


class IsolatedProcessError(RuntimeError):
    pass


def _target(q: Any, fn: Callable[..., Any], args: tuple[Any, ...],
            kwargs: dict[str, Any]) -> None:
    try:
        q.put(("ok", fn(*args, **kwargs)))
    except BaseException as e:
        q.put(("err", f"{type(e).__name__}: {e}"))


def run_isolated(fn: Callable[..., T], *args: Any, timeout: float = 120.0,
                 **kwargs: Any) -> T:
    """Call ``fn(*args, **kwargs)`` in a spawned process. ``fn`` and the result must be
    picklable. Raises IsolationTimeoutError / IsolatedProcessError."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue(maxsize=1)
    p = ctx.Process(target=_target, args=(q, fn, args, kwargs), daemon=True)
    p.start()
    try:
        deadline = time.monotonic() + timeout
        while True:
            try:
                status, payload = q.get(timeout=min(0.5, max(0.01, deadline - time.monotonic())))
                break
            except queue.Empty:
                if not p.is_alive():
                    # died without reporting: crash (segfault, abort, OOM kill)
                    raise IsolatedProcessError(
                        f"child exited with code {p.exitcode} without a result") from None
                if time.monotonic() >= deadline:
                    p.kill()
                    raise IsolationTimeoutError(
                        f"{getattr(fn, '__name__', fn)} exceeded {timeout}s") from None
    finally:
        p.join(5)
        if p.is_alive():
            p.kill()
    if status == "err":
        raise IsolatedProcessError(payload)
    result: T = payload
    return result
