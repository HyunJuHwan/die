"""EXP-008: build the derived precision variants and check them against the FP32 originals.

    .venv-ml\\Scripts\\python -m document_intelligence.evaluation.model_variants_build [--out f]

Calibration data (static INT8) come ONLY from the Tuning profile's DocLayNet v0.2 and smoke
pages (owner decision 2026-12-01: KDoc is never used for calibration). det calibration inputs
are the detector's own preprocessed page tensors; rec inputs are the recogniser batches of the
crops the FP32 pipeline finds on those pages (same resize, sort and batch size as inference).
For every variant the output difference against the original on held-in calibration inputs is
recorded (max abs, argmax agreement for rec). Document text is never logged.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from document_intelligence.runtime.onnx_session import Device

CALIB_DATASETS = ("doclaynet_en_v02", "smoke")  # never kdoc (owner decision 2026-12-01)
# Percentile calibration keeps every activation in RAM (histograms) and needs equal shapes:
# det 6 pages (one 960 px centre tile each), rec 8 full batches padded to one width (the full
# 128 and then 24 rec batches exhausted 32 GB RAM, 2026-12-02); see _homogeneous
PCT_DET_PAGES = 6
PCT_REC_BATCHES = 8
PCT_TILE = 960


def calibration_samples(max_pages: int | None = None) -> list[Any]:
    from document_intelligence.evaluation.ocr_profiles import load_profile

    prof = load_profile("tuning")
    out = [s for ds in CALIB_DATASETS for s in prof.get(ds, [])]
    if any(getattr(s, "dataset", "").startswith("kdoc") for s in out):  # pragma: no cover
        raise RuntimeError("KDoc must not be used for calibration")
    return out[:max_pages] if max_pages else out


def collect_inputs(samples: list[Any], rec_batches_per_page: int = 4
                   ) -> tuple[list[Any], list[Any]]:
    import numpy as np

    from document_intelligence.evaluation.ocr_bench import _load_rgb
    from document_intelligence.ocr.crop import crop_quad
    from document_intelligence.ocr.detection import filter_degenerate
    from document_intelligence.ocr.preprocess import (
        ensure_bgr_u8,
        rec_batch_width,
        resize_norm_rec,
    )
    from document_intelligence.pipeline.dococr import DocOCRConfig, DocOCREngine

    eng = DocOCREngine(DocOCRConfig(device="cpu", space_bias_ko=0.0))
    eng.load()
    det_in: list[Any] = []
    rec_in: list[Any] = []
    rec = eng.recognizer
    for s in samples:
        img = ensure_bgr_u8(_load_rgb(s))
        tensor, _ = eng.detector.preprocess(img)
        det_in.append(tensor)
        res = eng.detector.detect(img)
        crops = [crop_quad(img, b.quad).image for b in filter_degenerate(res.boxes)]
        crops.sort(key=lambda c: c.shape[1] / max(c.shape[0], 1))
        for b0 in range(0, len(crops), rec.batch_size)[:rec_batches_per_page]:
            part = crops[b0:b0 + rec.batch_size]
            bw = rec_batch_width(part, rec.spec)
            rec_in.append(np.stack([resize_norm_rec(c, bw, rec.spec)[0] for c in part]))
    return det_in, rec_in


def _homogeneous(kind: str, inputs: list[Any]) -> list[Any]:
    """Percentile (histogram) calibration in ORT 1.32 stacks the activations of all inputs and
    fails on varying shapes, and keeps them all in RAM. So: det -> one centre tile of
    PCT_TILE x PCT_TILE from each of PCT_DET_PAGES evenly spaced pages (real page content,
    same normalisation); rec -> PCT_REC_BATCHES evenly spaced full batches, right-padded with 0
    (the recogniser's own padding value) to their common width."""
    import numpy as np

    if kind == "det":
        sel = inputs[:: max(1, len(inputs) // PCT_DET_PAGES)][:PCT_DET_PAGES]
        out = []
        for x in sel:
            h, w = x.shape[2], x.shape[3]
            t = min(PCT_TILE, h - h % 32, w - w % 32)
            y0, x0 = (h - t) // 2 // 32 * 32, (w - t) // 2 // 32 * 32
            out.append(np.ascontiguousarray(x[:, :, y0:y0 + PCT_TILE, x0:x0 + PCT_TILE]))
        size = min(o.shape[2] for o in out), min(o.shape[3] for o in out)
        return [np.ascontiguousarray(o[:, :, :size[0], :size[1]]) for o in out]
    full = [b for b in inputs if b.shape[0] == max(x.shape[0] for x in inputs)]
    sel = full[:: max(1, len(full) // PCT_REC_BATCHES)][:PCT_REC_BATCHES]
    width = max(b.shape[3] for b in sel)
    return [np.pad(b, ((0, 0), (0, 0), (0, 0), (0, width - b.shape[3]))) for b in sel]


def _feeder(inputs: list[Any]) -> Callable[[], Iterator[dict[str, Any]]]:
    def gen() -> Iterator[dict[str, Any]]:
        return ({"x": x} for x in inputs)  # both PP-OCRv5 models name their input "x"

    return gen


def _compare(orig: Path, derived: Path, inputs: list[Any], device: Device, kind: str
             ) -> dict[str, Any]:
    import numpy as np

    from document_intelligence.runtime.onnx_session import create_session

    a = create_session(orig, device, strict=True, cuda_options={"use_tf32": 0}).session
    b = create_session(derived, device, strict=True, cuda_options={"use_tf32": 0}).session
    name = a.get_inputs()[0].name
    mx = 0.0
    agree = total = 0
    for x in inputs:
        ya = a.run(None, {name: x})[0]
        yb = b.run(None, {b.get_inputs()[0].name: x})[0].astype(np.float32)
        mx = max(mx, float(np.abs(ya - yb).max()))
        if kind == "rec":
            agree += int((ya.argmax(-1) == yb.argmax(-1)).sum())
            total += int(ya.shape[0] * ya.shape[1])
        else:
            agree += int(((ya > 0.3) == (yb > 0.3)).sum())
            total += int(ya.size)
    return {"device": device, "inputs": len(inputs), "max_abs_diff": mx,
            ("argmax_frame_agreement" if kind == "rec" else "binary_pixel_agreement@0.3"):
                agree / total if total else None}


def build_all(log: Any = print, max_pages: int | None = None,
              static: tuple[str, ...] = ("int8_qdq_minmax", "int8_qdq_pct"),
              kinds: tuple[str, ...] = ("det", "rec")) -> dict[str, Any]:
    from document_intelligence.adapters.ocr.model_variants import (
        build_int8_static,
        load_variant,
        variant_path,
    )
    from document_intelligence.adapters.ocr.ppocr_onnx import DEFAULT_MODELS_DIR

    models = {"det": DEFAULT_MODELS_DIR / "ppocr.v5.mobile_det" / "inference.onnx",
              "rec": DEFAULT_MODELS_DIR / "ppocr.v5.korean_mobile_rec" / "inference.onnx"}
    derived = DEFAULT_MODELS_DIR / "derived"
    samples = calibration_samples(max_pages)
    log(f"[variants] calibration pages: {len(samples)} ({', '.join(CALIB_DATASETS)})")
    det_in, rec_in = collect_inputs(samples)
    note = {"profile": "tuning", "datasets": list(CALIB_DATASETS), "pages": len(samples),
            "det_inputs": len(det_in), "rec_batches": len(rec_in),
            "kdoc_used": False, "page_ids_sha256": __import__("hashlib").sha256(
                "\n".join(sorted(s.id for s in samples)).encode()).hexdigest()}
    out: dict[str, Any] = {"calibration": note, "models": {}}
    for kind, src in models.items():
        if kind not in kinds:
            continue
        res: dict[str, Any] = {}
        inputs = det_in if kind == "det" else rec_in
        check = inputs[:: max(1, len(inputs) // 8)][:8]
        for v in ("opset13", "fp16", "int8_dyn"):
            p, rec = load_variant(src, derived, v)
            dev: Device = "cuda" if v == "fp16" else "cpu"
            res[v] = {"record": rec, "check": _compare(src, p, check, dev, kind)}
            log(f"[variants] {kind} {v}: {res[v]['check']}")
        base13, _ = load_variant(src, derived, "opset13")
        for v in static:
            dst = variant_path(src, derived, v)
            use = inputs if "minmax" in v else _homogeneous(kind, inputs)
            rec = build_int8_static(base13, dst, src, v, _feeder(use),
                                    {**note, "inputs_used": len(use),
                                     "input_shapes": sorted({tuple(u.shape) for u in use})})
            res[v] = {"record": rec, "check": _compare(src, dst, check, "cpu", kind)}
            log(f"[variants] {kind} {v}: {res[v]['check']}")
        out["models"][kind] = res
    return out


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - build entry
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--max-pages", type=int)
    ap.add_argument("--static", default="int8_qdq_minmax,int8_qdq_pct",
                    help="static INT8 variants to (re)build")
    ap.add_argument("--models", default="det,rec")
    a = ap.parse_args(argv)
    res = build_all(log=lambda m: print(m, file=sys.stderr), max_pages=a.max_pages,
                    static=tuple(a.static.split(",")), kinds=tuple(a.models.split(",")))
    text = json.dumps(res, indent=1, default=str)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text[-2000:])
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
