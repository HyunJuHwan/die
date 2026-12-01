"""Peak RAM / VRAM measurement during a block of work.

RAM: a background thread samples the process working set (Windows: GetProcessMemoryInfo via
ctypes; Linux: /proc/self/status VmRSS; else psutil if installed).
VRAM: NVML device memory used, minus the baseline at start (``method='nvml_device_delta'``).
On Windows/WDDM per-process VRAM is usually unavailable, so the device delta also includes
other processes' changes during the window — the method is recorded with every number.
torch's own allocator peak can be added by adapters via ``extra``.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any


def current_rss_bytes() -> int | None:
    if sys.platform == "win32":
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k32: Any = ctypes.WinDLL("kernel32")  # type: ignore[attr-defined,unused-ignore]
        psapi: Any = ctypes.WinDLL("psapi")  # type: ignore[attr-defined,unused-ignore]
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        h = k32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(ctypes.c_void_p(h), ctypes.byref(pmc), pmc.cb):
            return int(pmc.WorkingSetSize)
        return None
    if os.path.exists("/proc/self/status"):
        with open("/proc/self/status", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except ImportError:
        return None


def _nvml_used() -> int | None:
    try:
        import pynvml
    except ImportError:
        return None
    try:
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return int(pynvml.nvmlDeviceGetMemoryInfo(h).used)
    except Exception:
        return None


@dataclass
class ResourceReport:
    wall_ms: float
    peak_rss_mb: float | None
    rss_start_mb: float | None
    peak_vram_delta_mb: float | None
    vram_method: str | None
    extra: dict[str, float] = field(default_factory=dict)


def _children_rss_bytes() -> int | None:
    """Sum of RSS of all descendant processes (psutil), e.g. a Tesseract CLI call."""
    try:
        import psutil
    except ImportError:
        return None
    total = 0
    try:
        for c in psutil.Process().children(recursive=True):
            try:
                total += int(c.memory_info().rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    except psutil.Error:
        return None
    return total


class ResourceMonitor:
    """``vram_baseline_bytes``: subtract this device-usage value instead of the usage at
    ``__enter__`` (e.g. a value read *before* a model was loaded, so in-process and
    subprocess systems are measured from the same point; OCR bench review fix). The
    absolute device peak is reported in ``extra['peak_vram_device_mb']`` either way."""

    def __init__(self, interval_s: float = 0.01, vram: bool = True,
                 children: bool = False, vram_baseline_bytes: int | None = None) -> None:
        self.interval = interval_s
        self.vram = vram
        self.children = children
        self.vram_baseline_bytes = vram_baseline_bytes
        self._peak_children = 0
        self._stop = threading.Event()
        self._peak_rss = 0
        self._peak_vram = 0
        self.report: ResourceReport | None = None
        self.extra: dict[str, float] = {}

    def _poll(self) -> None:
        while not self._stop.is_set():
            r = current_rss_bytes()
            if r is not None:
                self._peak_rss = max(self._peak_rss, r)
            if self.vram:
                v = _nvml_used()
                if v is not None:
                    self._peak_vram = max(self._peak_vram, v)
            if self.children:
                c = _children_rss_bytes()
                if c is not None:
                    self._peak_children = max(self._peak_children, c)
            self._stop.wait(self.interval)

    def __enter__(self) -> ResourceMonitor:
        self._rss0 = current_rss_bytes()
        now = _nvml_used() if self.vram else None
        self._vram0 = (self.vram_baseline_bytes if (self.vram and now is not None and
                                                     self.vram_baseline_bytes is not None)
                       else now)
        self._peak_rss = self._rss0 or 0
        self._peak_vram = max(now or 0, self._vram0 or 0)
        self._t0 = time.perf_counter()
        self._th = threading.Thread(target=self._poll, daemon=True)
        self._th.start()
        return self

    def __exit__(self, et: type[BaseException] | None, e: BaseException | None,
                 tb: TracebackType | None) -> None:
        wall = (time.perf_counter() - self._t0) * 1000
        self._stop.set()
        self._th.join(1)
        r = current_rss_bytes()
        if r is not None:
            self._peak_rss = max(self._peak_rss, r)
        mb = 1024 * 1024
        if self.children:
            self.extra["peak_children_rss_mb"] = self._peak_children / mb
        if self._vram0 is not None:
            self.extra["peak_vram_device_mb"] = self._peak_vram / mb
            self.extra["vram_baseline_mb"] = self._vram0 / mb
        self.report = ResourceReport(
            wall_ms=wall,
            peak_rss_mb=self._peak_rss / mb if self._rss0 is not None else None,
            rss_start_mb=self._rss0 / mb if self._rss0 is not None else None,
            peak_vram_delta_mb=(self._peak_vram - self._vram0) / mb
            if self._vram0 is not None else None,
            vram_method="nvml_device_delta" if self._vram0 is not None else None,
            extra=dict(self.extra),
        )
