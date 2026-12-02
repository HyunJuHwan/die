"""VRAM decomposition of DocOCR CUDA (A-9 / Quality Gate 12; approval §8).

    .venv-ml\\Scripts\\python -m document_intelligence.evaluation.ocr_vram --pages 6

Each configuration runs in a **fresh process** (CUDA context and ORT arenas start empty) and
records device-wide used VRAM (NVML) at these phases:

``idle`` (before onnxruntime import) → ``det_session`` → ``rec_session`` (model loading) →
``det_warm`` / ``rec_warm`` → peak while detecting N pages → peak while recognising their crops
with batch size 1 / 6 / 16 → ``post_inference`` (sessions alive, arena retained) →
``released`` (sessions deleted, ``gc``).

Limits (recorded in the output): on Windows WDDM NVML reports device-wide memory only; the
per-process value (``nvmlDeviceGetComputeRunningProcesses``) is usually unavailable, so other
GPU applications move the numbers (their usage is logged before and after). ORT does not expose
its arena size; the provider options (``arena_extend_strategy``, ``gpu_mem_limit``) are
recorded so a later change (EXP-007) can be compared.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import threading
import time
from typing import Any


def _used_mb() -> float | None:
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return float(pynvml.nvmlDeviceGetMemoryInfo(h).used) / 2**20
    except Exception:  # NVML missing or failing: reported as None
        return None


def _process_vram_mb() -> float | None:
    try:
        import os

        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h):
            if p.pid == os.getpid() and p.usedGpuMemory:
                return float(p.usedGpuMemory) / 2**20
    except Exception:  # WDDM: not available
        return None
    return None


class _Peak:
    def __init__(self, interval: float = 0.005) -> None:
        self.interval = interval
        self.peak = 0.0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            v = _used_mb()
            if v is not None:
                self.peak = max(self.peak, v)
            self._stop.wait(self.interval)

    def __enter__(self) -> _Peak:
        v = _used_mb()
        self.peak = v or 0.0
        self._t.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._t.join()
        v = _used_mb()
        if v is not None:
            self.peak = max(self.peak, v)


def measure(pages: int, batch_sizes: list[int], config: str | None = None) -> dict[str, Any]:
    """One fresh-process measurement (called in a child process). ``config`` = optional
    ``<EXP-id>/<config>`` overrides (EXP-007: CUDA EP options one at a time)."""
    from document_intelligence.evaluation.baseline_meta import load_snapshot

    out: dict[str, Any] = {"phases_mb": {}, "load_before": load_snapshot()}
    ph = out["phases_mb"]
    ph["idle"] = _used_mb()
    from PIL import Image

    from document_intelligence.evaluation.ocr_data import load_samples, sample_image_path
    from document_intelligence.ocr.crop import crop_quad
    from document_intelligence.ocr.detection import filter_degenerate
    from document_intelligence.ocr.preprocess import ensure_bgr_u8
    from document_intelligence.pipeline.dococr import DocOCRConfig, DocOCREngine

    overrides: dict[str, Any] = {}
    if config:
        from document_intelligence.evaluation.ocr_bench import load_experiment_config

        overrides = {k: v for k, v in load_experiment_config(config).items()
                     if not k.startswith("_")}
    out["config"] = {"ref": config, "overrides": overrides}
    eng = DocOCREngine(DocOCRConfig(device="cuda", **overrides))
    eng._check_gate()
    eng.detector.load()
    ph["det_session"] = _used_mb()
    eng.recognizer.load()
    ph["rec_session"] = _used_mb()
    sess = eng.detector.session
    out["provider_options"] = sess.get_provider_options().get("CUDAExecutionProvider")
    out["providers"] = {"det": sess.get_providers(),
                        "rec": eng.recognizer.session.get_providers()}
    per = max(1, pages // 3)
    imgs = []
    for d in ("smoke", "doclaynet_en", "kdoc_ko"):
        for s in load_samples(d)[:per]:
            with Image.open(sample_image_path(s)) as pil:
                imgs.append(ensure_bgr_u8(pil.convert("RGB")))
    det0 = eng.detector.detect(imgs[0])
    ph["det_warm"] = _used_mb()
    crops_all = []
    with _Peak() as pk:
        for im in imgs:
            res = eng.detector.detect(im)
            crops_all += [crop_quad(im, b.quad).image for b in filter_degenerate(res.boxes)]
    ph["det_peak"] = pk.peak
    out["det_input_shapes"] = None if det0 is None else "per page, limit min:64"
    out["crops"] = len(crops_all)
    eng.recognizer.recognize(crops_all[:6])
    ph["rec_warm"] = _used_mb()
    for bs in batch_sizes:
        eng.recognizer.batch_size = bs
        with _Peak() as pk:
            t0 = time.perf_counter()
            eng.recognizer.recognize(crops_all)
            dt = (time.perf_counter() - t0) * 1e3
        ph[f"rec_peak_bs{bs}"] = pk.peak
        out[f"rec_ms_bs{bs}"] = dt
    ph["post_inference"] = _used_mb()
    out["process_vram_mb"] = _process_vram_mb()
    del eng, sess
    gc.collect()
    time.sleep(0.5)
    ph["released"] = _used_mb()
    out["load_after"] = load_snapshot()
    idle = ph["idle"] or 0.0
    out["delta_from_idle_mb"] = {k: (v - idle if v is not None else None) for k, v in ph.items()}
    return out


def run(pages: int = 6, batch_sizes: list[int] | None = None, repeats: int = 2,
        log: Any = print, config: str | None = None) -> dict[str, Any]:
    from document_intelligence.evaluation.measure_lock import measurement_lock

    bss = batch_sizes or [1, 6, 16]
    results = []
    with measurement_lock("ocr vram decomposition"):
        for i in range(repeats):
            r = subprocess.run(  # noqa: S603 - same interpreter, fixed module
                [sys.executable, "-B", "-m", "document_intelligence.evaluation.ocr_vram",
                 "--child", "--pages", str(pages), "--batch-sizes", ",".join(map(str, bss)),
                 *(["--config", config] if config else [])],
                capture_output=True, text=True, timeout=1800, check=False)
            if r.returncode != 0:
                results.append({"error": r.stderr[-2000:]})
                log(f"[vram] repeat {i}: failed")
                continue
            results.append(json.loads(r.stdout.strip().splitlines()[-1]))
            log(f"[vram] repeat {i}: ok")
    return {"pages": pages, "batch_sizes": bss, "config": config, "repeats": results,
            "method": "NVML device-wide used memory (WDDM), fresh process per repeat; "
                      "peak sampled every 5 ms",
            "limits": ["device-wide: other GPU apps included (see load_before/after)",
                       "per-process VRAM unavailable under WDDM (process_vram_mb None)",
                       "ORT arena size not exposed; provider options recorded"]}


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - measurement entry
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=6)
    ap.add_argument("--batch-sizes", default="1,6,16")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--config", help="<EXP-id>/<config> DocOCRConfig overrides")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    bss = [int(x) for x in a.batch_sizes.split(",")]
    if a.child:
        print(json.dumps(measure(a.pages, bss, a.config), default=str))
        return 0
    res = run(a.pages, bss, a.repeats, log=lambda m: print(m, file=sys.stderr), config=a.config)
    text = json.dumps(res, indent=2, default=str)
    if a.out:
        from pathlib import Path

        Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
