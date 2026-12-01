"""Baseline metadata for OCR benchmark runs (A-1; requirement §4, approval §3).

A run is a usable baseline only if ``run.json`` carries the 15 required items plus the two
commits (OCR engine vs evaluation harness). :func:`missing_baseline_items` lists what is
absent; the test-suite and ``ocr bench`` use it so a run without them cannot be mistaken for
a frozen baseline.

Item -> where it lives in ``run.json``:

====================== =========================================================
git commit             ``baseline_meta.git`` (harness = HEAD, engine = last commit touching
                       the OCR engine paths, dirty flag + SHA-256 of ``git diff HEAD``)
model revision         ``systems.<s>.det_revision / rec_revision`` (DocOCR)
model weight hash      ``systems.<s>.model_files`` (SHA-256 per file, verified at load)
dictionary hash        ``systems.<s>.dictionary.sha256`` (blank + characters + space, in order)
dataset revision       ``baseline_meta.datasets.<d>.source_revision``
dataset manifest       ``baseline_meta.datasets.<d>.samples_jsonl_sha256`` + profile SHA-256
runtime version        ``environment.packages``
execution provider     ``systems.<s>.det_ep / rec_ep`` (actual, not requested)
hardware               ``baseline_meta.hardware``
precision              ``systems.<s>.precision``
configuration          ``systems.<s>.config`` + ``config_sha256``
preprocessing          ``systems.<s>.preprocessing``
postprocessing         ``systems.<s>.postprocessing``
random seed            ``baseline_meta.rng``
evaluation protocol    ``baseline_meta.protocol``
====================== =========================================================

Reading hardware facts is read-only (registry values, ``powercfg /getactivescheme``, NVML);
nothing is changed on the system.
"""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from document_intelligence.evaluation.datasets import MANIFEST_DIR, REPO_ROOT

ENGINE_PATHS = ("src/document_intelligence/ocr", "src/document_intelligence/pipeline",
                "src/document_intelligence/adapters/ocr", "src/document_intelligence/runtime",
                "configs/models", "configs/models.lock.json")
DATASET_SOURCES = {"smoke": "smoke", "doclaynet_en": "doclaynet_v12_test",
                   "doclaynet_en_v02": "doclaynet_v12_test", "kdoc_ko": "kdoc_ocrbench_v2",
                   "kdoc_ko_v02": "kdoc_ocrbench_v2"}
REQUIRED_RUN = ("git", "datasets", "hardware", "rng", "protocol")
REQUIRED_DOCOCR = ("det_revision", "rec_revision", "model_files", "dictionary", "det_ep",
                   "rec_ep", "precision", "config", "config_sha256", "preprocessing",
                   "postprocessing")


def _run(*args: str, timeout: float = 10) -> str | None:
    try:
        r = subprocess.run(list(args), cwd=REPO_ROOT, capture_output=True, text=True,  # noqa: S603
                           timeout=timeout, check=False, encoding="utf-8", errors="replace")
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def git_info() -> dict[str, Any]:
    head = _run("git", "rev-parse", "HEAD")
    engine = _run("git", "log", "-1", "--format=%H", "--", *ENGINE_PATHS)
    status = _run("git", "status", "--porcelain", "--untracked-files=no")
    if status is None:  # git failed: the tree state is unknown, never assume clean (M9)
        return {"harness_commit": head, "engine_commit": engine, "dirty": "unknown",
                "dirty_files": None, "diff_sha256": None, "baseline_eligible": False,
                "git_error": "git status failed", "engine_paths": list(ENGINE_PATHS)}
    diff = _run("git", "diff", "HEAD") if status else ""
    return {"harness_commit": head, "engine_commit": engine, "dirty": bool(status),
            "dirty_files": status.splitlines() if status else [],
            "diff_sha256": hashlib.sha256((diff or "").encode()).hexdigest() if status
            else None,
            "baseline_eligible": bool(head) and not status and diff is not None,
            "engine_paths": list(ENGINE_PATHS)}


def _cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor()


def _sac_state() -> str:
    """Windows Smart App Control: 0 off, 1 on (enforce), 2 evaluation (read-only query)."""
    if sys.platform != "win32":
        return "n/a"
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"SYSTEM\CurrentControlSet\Control\CI\Policy") as k:
            v = int(winreg.QueryValueEx(k, "VerifiedAndReputablePolicyState")[0])
        return {0: "off", 1: "on", 2: "evaluation"}.get(v, str(v))
    except OSError:
        return "unknown"


def _ram_total_gb() -> float | None:
    try:
        import psutil

        total: int = psutil.virtual_memory().total
        return round(total / 2**30, 1)
    except ImportError:
        return None


def _gpu_snapshot() -> dict[str, Any]:
    try:
        import pynvml
    except ImportError:
        return {"status": "no NVML bindings"}
    try:
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        util = pynvml.nvmlDeviceGetUtilizationRates(h)
        name = pynvml.nvmlDeviceGetName(h)
        drv = pynvml.nvmlSystemGetDriverVersion()
        procs: list[str] = []
        try:
            import psutil

            seen = set()
            for fn in (pynvml.nvmlDeviceGetGraphicsRunningProcesses,
                       pynvml.nvmlDeviceGetComputeRunningProcesses):
                for p in fn(h):
                    if p.pid in seen:
                        continue
                    seen.add(p.pid)
                    try:
                        procs.append(psutil.Process(p.pid).name())
                    except Exception:  # process may have exited
                        procs.append("?")
        except Exception:  # best effort under WDDM
            procs = ["(unavailable)"]
        out = {"gpu": name if isinstance(name, str) else name.decode(),
               "driver": drv if isinstance(drv, str) else drv.decode(),
               "vram_total_mb": mem.total // 2**20, "vram_used_mb": mem.used // 2**20,
               "gpu_util_pct": util.gpu, "processes_using_gpu": sorted(procs),
               "note": "WDDM: device-wide memory; per-process VRAM is not reliable"}
        pynvml.nvmlShutdown()
        return out
    except Exception as e:  # NVML errors are reported, not raised
        return {"status": f"NVML error: {type(e).__name__}"}


def _cpu_load(seconds: float = 1.0) -> float | None:
    try:
        import psutil

        v: float = psutil.cpu_percent(interval=seconds)
        return float(v)
    except ImportError:
        return None


def _power_scheme() -> dict[str, str] | None:
    """Active Windows power scheme: GUID (stable) + name decoded with the console code page
    (powercfg prints localised text in the OEM code page, e.g. cp949)."""
    if sys.platform != "win32":
        return None
    import re

    try:
        r = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True,  # noqa: S607
                           timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    raw = r.stdout
    text = None
    for enc in ("utf-8", "cp949", "mbcs"):
        try:
            text = raw.decode(enc)
            break
        except (UnicodeDecodeError, LookupError):
            continue
    text = text or raw.decode("utf-8", "replace")
    m = re.search(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\s*\((.*)\)",
                  text, re.I)
    known = {"381b4222-f694-41f0-9685-ff5bb260df2e": "Balanced",
             "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c": "High performance",
             "a1841308-3541-4fab-bc81-f71556f20b4a": "Power saver"}
    if not m:
        return {"raw": text.strip()}
    guid = m.group(1).lower()
    return {"guid": guid, "name": m.group(2).strip(), "standard_name": known.get(guid, "custom")}


def hardware_info() -> dict[str, Any]:
    power = _power_scheme()
    return {"cpu": _cpu_name(), "logical_cpus": os.cpu_count(), "ram_total_gb": _ram_total_gb(),
            "os": platform.platform(), "power_scheme": power,
            "smart_app_control": _sac_state()}


def load_snapshot() -> dict[str, Any]:
    """Background load right before a measurement (recorded, not controlled)."""
    return {"cpu_percent_1s": _cpu_load(), "gpu": _gpu_snapshot()}


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset_info(names: list[str]) -> dict[str, Any]:
    import json

    from document_intelligence.evaluation.ocr_data import OCR_EVAL_DIR

    out: dict[str, Any] = {}
    for d in names:
        f = OCR_EVAL_DIR / d / "samples.jsonl"
        src = DATASET_SOURCES.get(d)
        rev = None
        if src and (MANIFEST_DIR / src / "manifest.json").is_file():
            rev = json.loads((MANIFEST_DIR / src / "manifest.json").read_text(
                encoding="utf-8")).get("source_revision") or "generated"
        out[d] = {"samples_jsonl_sha256": file_sha256(f) if f.is_file() else None,
                  "source_manifest": src, "source_revision": rev}
    return out


def protocol_info(protocol: str, repeat: int, warmup_pages: int = 1) -> dict[str, Any]:
    from document_intelligence.evaluation.metrics.ocr_ext import PROTOCOL_VERSION

    return {"version": "ocr-eval-v0.1" if protocol == "v0.1" else PROTOCOL_VERSION,
            "detection_iou": 0.5, "dont_care": "ICDAR 2015 (valid GT matched first; unmatched "
            "predictions >50% inside an ignored region are dropped)",
            "text_normalisation": "NFC + whitespace collapsed (norm_text)",
            "presence": "semi-global edit distance (Myers bit-parallel) <= max_diffs; "
                        "no-ws variant removes all whitespace on both sides",
            "aligned_cer": "(Σ ED matched + Σ|unmatched GT| + Σ|unmatched pred|) / Σ|GT|",
            "latency": f"wall time per page, {warmup_pages} un-timed warm-up page per system "
                       f"and dataset, repeat {repeat}; cached rows excluded",
            "repeat": repeat, "warmup_pages": warmup_pages}


def run_baseline_meta(datasets: list[str], protocol: str, repeat: int,
                      profile: dict[str, Any] | None = None) -> dict[str, Any]:
    from document_intelligence.evaluation.stats import DEFAULT_SEED

    return {"git": git_info(), "hardware": hardware_info(), "load_at_start": load_snapshot(),
            "datasets": dataset_info(datasets), "profile": profile,
            "rng": {"inference": "none (deterministic ONNX inference, no sampling)",
                    "bootstrap_seed_default": DEFAULT_SEED},
            "protocol": protocol_info(protocol, repeat)}


def missing_baseline_items(run: dict[str, Any]) -> list[str]:
    """Names of required items absent from a ``run.json`` (empty list = complete)."""
    miss: list[str] = []
    bm = run.get("baseline_meta") or {}
    miss += [f"baseline_meta.{k}" for k in REQUIRED_RUN if not bm.get(k)]
    if not (run.get("environment") or {}).get("packages"):
        miss.append("environment.packages")
    for name, s in (run.get("systems") or {}).items():
        if "error" in s or s.get("system") != "DocOCR":
            continue
        miss += [f"systems.{name}.{k}" for k in REQUIRED_DOCOCR if s.get(k) in (None, {}, "")]
    return miss
