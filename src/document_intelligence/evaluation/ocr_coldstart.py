"""Cold-start latency: a fresh process per measurement (import + model load + first page).

DocOCR runs in a spawned interpreter (``runtime.isolation``); the official PaddleOCR runs as
``run_ref.py cold`` in its own venv. The parent measures the whole wall time including
interpreter start-up; the child reports its internal split. ``repeat`` fresh processes per
system, median reported. Disk cache is warm after the first repeat (OS file cache), which is
stated in the report rather than hidden.
"""

from __future__ import annotations

import json
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

from document_intelligence.evaluation.ocr_bench import REF_GPU_PY, REF_PY, REF_SCRIPT


def _dococr_cold(device: str, rec_model: str, image: str) -> dict[str, float]:
    t0 = time.perf_counter()
    from PIL import Image

    from document_intelligence.pipeline.dococr import DocOCRConfig, DocOCREngine

    t1 = time.perf_counter()
    eng = DocOCREngine(DocOCRConfig(device=device, rec_model_id=rec_model))  # type: ignore[arg-type]
    eng.load()
    t2 = time.perf_counter()
    with Image.open(image) as im:
        img = im.convert("RGB")
    eng.ocr_image(img)
    t3 = time.perf_counter()
    eng.ocr_image(img)
    t4 = time.perf_counter()
    return {"import_ms": (t1 - t0) * 1e3, "construct_ms": (t2 - t1) * 1e3,
            "first_page_ms": (t3 - t2) * 1e3, "second_page_ms": (t4 - t3) * 1e3}


SPECS: dict[str, dict[str, str]] = {
    "dococr-cpu": {"kind": "dococr", "device": "cpu"},
    "dococr-cuda": {"kind": "dococr", "device": "cuda"},
    "paddleocr-ref-cpu": {"kind": "ref", "device": "cpu"},
    "paddleocr-ref-gpu": {"kind": "ref", "device": "gpu:0"},
}


def run_coldstart(image: Path, systems: list[str], repeat: int = 3) -> dict[str, Any]:
    from document_intelligence.runtime.isolation import run_isolated

    out: dict[str, Any] = {"image_px": None, "repeat": repeat, "systems": {}}
    from PIL import Image

    with Image.open(image) as im:
        out["image_px"] = list(im.size)
    for name in systems:
        spec = SPECS[name]
        runs: list[dict[str, float]] = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            if spec["kind"] == "dococr":
                child = run_isolated(_dococr_cold, spec["device"], "ppocr.v5.korean_mobile_rec",
                                     str(image), timeout=600)
            else:
                py = REF_GPU_PY if spec["device"].startswith("gpu") else REF_PY
                r = subprocess.run(  # noqa: S603 - fixed interpreter + script
                    [str(py), "-I", str(REF_SCRIPT), "cold", "--image", str(image),
                     "--device", spec["device"]], capture_output=True, timeout=900, check=False)
                if r.returncode != 0:
                    raise RuntimeError(r.stderr.decode("utf-8", "replace")[-1500:])
                child = json.loads(r.stdout.decode("utf-8").strip().splitlines()[-1])
            wall = (time.perf_counter() - t0) * 1e3
            child = {k: v for k, v in child.items() if isinstance(v, (int, float))}
            runs.append({"process_wall_to_second_page_ms": wall, **child})
        keys = runs[0].keys()
        out["systems"][name] = {
            "median": {k: statistics.median(r[k] for r in runs) for k in keys},
            "runs": runs,
            "cold_start_ms_definition": "import + construct/load + first page (child clock)",
        }
        m = out["systems"][name]["median"]
        m["cold_start_ms"] = m["import_ms"] + m["construct_ms"] + m["first_page_ms"]
    return out
