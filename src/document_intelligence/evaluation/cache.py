"""Prediction cache for OCR benchmark pages (A-5; requirement §8, approval §11).

The cache stores what a system *predicted* for one page image, keyed by everything that can
change that prediction:

* model files (SHA-256 of every file), dictionary SHA-256,
* the input image SHA-256,
* runtime: package versions that execute the model (onnxruntime, opencv, numpy) and the
  **actual** execution providers,
* code version: engine commit + SHA-256 of the uncommitted diff of the engine paths,
* the full inference configuration (pre/post-processing, decoder, batch, threads, device,
  precision) — ``config_sha256`` from ``DocOCREngine.describe()``.

Cached predictions are for **accuracy** only. Rows served from the cache are marked
``cached: true`` and are excluded from every latency / throughput statistic; they never stand
in for a new timing measurement. Location: ``data/cache/ocr_predictions`` (git-ignored).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from document_intelligence.evaluation.datasets import DATA_DIR

CACHE_DIR = DATA_DIR.parent / "cache" / "ocr_predictions"
KEY_VERSION = "pcache-v1"


def system_fingerprint(describe: dict[str, Any], packages: dict[str, Any],
                       engine_code: dict[str, Any]) -> dict[str, Any]:
    """The parts of a DocOCR system description that determine its predictions."""
    runtime_pkgs = {k: packages.get(k) for k in sorted(packages)
                    if k.lower() in {"onnxruntime", "onnxruntime-gpu", "opencv-python-headless",
                                     "opencv-python", "numpy", "pillow", "pypdfium2"}}
    fp = {"key_version": KEY_VERSION,
          "model_files": describe.get("model_files"),
          "dictionary": (describe.get("dictionary") or {}).get("sha256"),
          "det_ep": describe.get("det_ep"), "rec_ep": describe.get("rec_ep"),
          "precision": describe.get("precision"), "config_sha256": describe.get("config_sha256"),
          "runtime_packages": runtime_pkgs,
          "engine_commit": engine_code.get("engine_commit"),
          "engine_diff_sha256": engine_code.get("engine_diff_sha256")}
    missing = [k for k in ("model_files", "dictionary", "det_ep", "rec_ep", "precision",
                           "config_sha256", "engine_commit") if not fp.get(k)]
    if missing:
        raise ValueError(f"cannot build a cache key without {missing}")
    return fp


def fingerprint_sha256(fp: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(fp, sort_keys=True, default=str).encode()).hexdigest()


def page_key(system_fp_sha256: str, image_sha256: str) -> str:
    return hashlib.sha256(f"{system_fp_sha256}:{image_sha256}".encode()).hexdigest()


class PredictionCache:
    def __init__(self, root: Path = CACHE_DIR) -> None:
        self.root = root
        self.hits = 0
        self.misses = 0

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        p = self._path(key)
        if not p.is_file():
            self.misses += 1
            return None
        try:
            data: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self.misses += 1
            return None
        if data.get("key") != key:
            self.misses += 1
            return None
        self.hits += 1
        return data

    def put(self, key: str, pred: list[dict[str, Any]], meta: dict[str, Any]) -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"key": key, "pred": pred, "meta": meta},
                                  ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)
