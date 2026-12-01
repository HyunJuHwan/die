"""DocOCR profiling experiments (docs/research/ONNX_RUNTIME.md §6). Every number is measured
here; nothing is inferred. Pages: the first ``pages/3`` of each OCR eval set.

E1  model load: cold process (spawn) — import, session creation, first run — per model × EP
E2  per-stage latency (warm, median of repeats) CPU vs CUDA, with share of total
E3  preprocessing micro-benchmark: fused vs naive normalisation (time + peak bytes)
E4  CPU↔GPU transfer: run() with numpy I/O vs IOBinding on device; explicit H2D / D2H copy
E5  detector input resolution vs latency and detection accuracy (smoke + doclaynet_en)
E6  recognition batching: batch size 1/6/16/32 and ratio sorting on/off
E7  CPU intra-op threads
E8  CUDA TF32 on/off (speed; numerical effect is in ocr parity)
E9  CTC decoding cost: greedy vs prefix beam search (per line)
E10 execution-provider placement: ORT profiler trace, node count/time per EP, memcpy nodes
"""

from __future__ import annotations

import json
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from document_intelligence.evaluation.ocr_data import load_samples, sample_image_path


def _pages(n: int) -> list[Any]:
    from PIL import Image

    from document_intelligence.ocr.preprocess import ensure_bgr_u8

    per = max(1, n // 3)
    out = []
    for d in ("smoke", "doclaynet_en", "kdoc_ko"):
        for s in load_samples(d)[:per]:
            with Image.open(sample_image_path(s)) as im:
                out.append((s.id, ensure_bgr_u8(im.convert("RGB"))))
    return out


def _med(f: Callable[[], Any], n: int = 5) -> float:
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        f()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


# ---------------------------------------------------------------- E1 (spawned process)


def _cold_load(model_id: str, device: str, kind: str) -> dict[str, float]:
    import numpy as np

    t0 = time.perf_counter()
    import onnxruntime  # noqa: F401

    t1 = time.perf_counter()
    from document_intelligence.adapters.ocr.ppocr_onnx import PPOCRDetector, PPOCRRecognizer

    m = (PPOCRDetector(model_id, device) if kind == "det"  # type: ignore[arg-type]
         else PPOCRRecognizer(model_id, device))  # type: ignore[arg-type]
    t2 = time.perf_counter()
    m.load()
    t3 = time.perf_counter()
    x = (np.zeros((1, 3, 960, 736), np.float32) if kind == "det"
         else np.zeros((6, 3, 48, 320), np.float32))
    m.infer(x)
    t4 = time.perf_counter()
    m.infer(x)
    t5 = time.perf_counter()
    return {"import_ort_ms": (t1 - t0) * 1e3, "import_adapter_ms": (t2 - t1) * 1e3,
            "session_create_ms": (t3 - t2) * 1e3, "first_run_ms": (t4 - t3) * 1e3,
            "second_run_ms": (t5 - t4) * 1e3}


def e1_load() -> dict[str, Any]:
    from document_intelligence.runtime.isolation import run_isolated

    res: dict[str, Any] = {}
    for mid, kind in (("ppocr.v5.mobile_det", "det"), ("ppocr.v5.korean_mobile_rec", "rec")):
        for dev in ("cpu", "cuda"):
            res[f"{kind}-{dev}"] = run_isolated(_cold_load, mid, dev, kind, timeout=600)
    return res


# ------------------------------------------------------------------------------ E2


def e2_stages(pages: list[Any], repeat: int = 3) -> dict[str, Any]:
    from document_intelligence.pipeline.dococr import DocOCRConfig, DocOCREngine

    out: dict[str, Any] = {}
    devices: tuple[Literal["cpu", "cuda"], ...] = ("cpu", "cuda")
    for dev in devices:
        eng = DocOCREngine(DocOCRConfig(device=dev))
        eng.load()
        eng.ocr_image(pages[0][1], input_order="BGR")
        per_stage: dict[str, list[float]] = defaultdict(list)
        db_parts: dict[str, list[float]] = defaultdict(list)
        lines: list[int] = []
        crops_w: list[int] = []
        for _, img in pages:
            for _ in range(repeat):
                r = eng.ocr_image(img, input_order="BGR")
                for k, v in r.timings_ms.items():
                    per_stage[k].append(v)
                for k, v in r.det_stats.timings_ms.items():
                    db_parts[k].append(v)
            lines.append(len(r.lines))
            crops_w.extend(b["width"] for b in r.rec_batches)
        med = {k: statistics.median(v) for k, v in per_stage.items()}
        total = med.get("total", 0.0)
        out[dev] = {"median_ms": med,
                    "share_of_total": {k: v / total for k, v in med.items() if k != "total"},
                    "db_postprocess_parts_median_ms": {k: statistics.median(v)
                                                       for k, v in db_parts.items()},
                    "lines_per_page": lines, "rec_batch_widths": sorted(set(crops_w)),
                    "ep": eng.describe()["det_ep"]}
    return out


# ------------------------------------------------------------------------------ E3


def e3_preprocess(img: Any) -> dict[str, Any]:
    import tracemalloc

    import numpy as np

    from document_intelligence.ocr.preprocess import (
        IMAGENET_MEAN,
        IMAGENET_STD,
        normalize_to_chw,
        resize_for_detection,
    )

    resized, _ = resize_for_detection(img)

    def naive() -> Any:
        x: Any = resized.astype(np.float32) / 255.0
        x = (x - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
        return np.ascontiguousarray(x.transpose(2, 0, 1))

    def peak(f: Callable[[], Any]) -> int:
        tracemalloc.start()
        f()
        _, p = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return p

    a, b = naive(), normalize_to_chw(resized)
    return {"image_hw": list(img.shape[:2]), "det_input_hw": list(resized.shape[:2]),
            "resize_ms": _med(lambda: resize_for_detection(img)),
            "normalize_fused_ms": _med(lambda: normalize_to_chw(resized)),
            "normalize_naive_ms": _med(naive),
            "normalize_fused_peak_mb": peak(lambda: normalize_to_chw(resized)) / 2**20,
            "normalize_naive_peak_mb": peak(naive) / 2**20,
            "tensor_mb": b.nbytes / 2**20,
            "fused_vs_naive_max_abs": float(np.abs(a - b).max())}


# ------------------------------------------------------------------------------ E4


def e4_transfer(img: Any) -> dict[str, Any]:
    import numpy as np
    import onnxruntime as ort

    from document_intelligence.adapters.ocr.ppocr_onnx import PPOCRDetector, PPOCRRecognizer

    det = PPOCRDetector(device="cuda")
    det.load()
    x, _ = det.preprocess(img)
    rec = PPOCRRecognizer(device="cuda")
    rec.load()
    xr = np.zeros((6, 3, 48, 960), np.float32)
    out: dict[str, Any] = {}
    for name, model, inp in (("det", det, x), ("rec", rec, xr)):
        sess = model.session
        io = model._io()
        sess.run(None, {io.inputs[0].name: inp})
        def run_numpy(s: Any = sess, i: Any = io, a: Any = inp) -> None:
            s.run(None, {i.inputs[0].name: a})

        t_numpy = _med(run_numpy, 10)
        dev_in = ort.OrtValue.ortvalue_from_numpy(inp, "cuda", 0)
        b = sess.io_binding()
        b.bind_ortvalue_input(io.inputs[0].name, dev_in)
        b.bind_output(io.outputs[0].name, "cuda", 0)
        sess.run_with_iobinding(b)

        def run_bound(s: Any = sess, bb: Any = b) -> None:
            s.run_with_iobinding(bb)
            bb.synchronize_outputs()

        t_bound = _med(run_bound, 10)
        def h2d(a: Any = inp) -> None:
            ort.OrtValue.ortvalue_from_numpy(a, "cuda", 0)

        t_h2d = _med(h2d, 10)
        outv = b.get_outputs()[0]

        def d2h(o: Any = outv) -> None:
            o.numpy()

        t_d2h = _med(d2h, 10)
        out[name] = {"input_mb": inp.nbytes / 2**20,
                     "output_mb": float(np.prod(outv.shape())) * 4 / 2**20,
                     "run_numpy_io_ms": t_numpy, "run_iobinding_device_ms": t_bound,
                     "h2d_copy_ms": t_h2d, "d2h_copy_ms": t_d2h,
                     "transfer_share_estimate": (t_numpy - t_bound) / t_numpy if t_numpy else None}
    return out


# ------------------------------------------------------------------------------ E5


def e5_resolution(limit_pages: int = 64) -> dict[str, Any]:
    from document_intelligence.adapters.ocr.ppocr_onnx import PPOCRDetector
    from document_intelligence.evaluation.metrics.ocr import (
        GTLineBox,
        PredLineBox,
        aggregate,
        score_page,
    )
    from document_intelligence.ocr.detection import filter_degenerate

    samples = (load_samples("smoke") + load_samples("doclaynet_en"))[:limit_pages]
    from PIL import Image

    from document_intelligence.ocr.preprocess import ensure_bgr_u8

    imgs = []
    for s in samples:
        with Image.open(sample_image_path(s)) as im:
            imgs.append((s, ensure_bgr_u8(im.convert("RGB"))))
    out: dict[str, Any] = {}
    for label, lt, ls in (("min64(full-res)", "min", 64), ("max1600", "max", 1600),
                          ("max1280", "max", 1280), ("max960", "max", 960),
                          ("max736", "max", 736)):
        row: dict[str, Any] = {}
        for dev in ("cpu", "cuda"):
            det = PPOCRDetector(device=dev, limit_type=lt, limit_side_len=ls)  # type: ignore[arg-type]
            det.load()
            det.detect(imgs[0][1])
            inf, scores = [], []
            for s, img in imgs:
                r = det.detect(img)
                inf.append(r.timings_ms["det_infer"])
                if dev == "cuda":
                    gt = [GTLineBox(g["quad"], g["text"]) for g in (s.gt_lines or [])]
                    pred = [PredLineBox(b.quad.tolist(), "") for b in filter_degenerate(r.boxes)]
                    scores.append(score_page(gt, pred))
            row[f"{dev}_det_infer_p50_ms"] = statistics.median(inf)
            if scores:
                agg = aggregate(scores)
                row["det_hmean"] = agg["det"]["hmean"]
                row["det_precision"] = agg["det"]["precision"]
                row["det_recall"] = agg["det"]["recall"]
        out[label] = row
    return {"pages": len(imgs), "results": out}


# ------------------------------------------------------------------------------ E6/E7/E8/E9


def _crops(pages: list[Any]) -> list[Any]:
    from document_intelligence.adapters.ocr.ppocr_onnx import PPOCRDetector
    from document_intelligence.ocr.crop import crop_quad

    det = PPOCRDetector(device="cpu")
    det.load()
    crops = []
    for _, img in pages:
        for b in det.detect(img).boxes:
            crops.append(crop_quad(img, b.quad).image)
    return crops


def e6_batching(crops: list[Any]) -> dict[str, Any]:
    from document_intelligence.adapters.ocr.ppocr_onnx import PPOCRRecognizer

    out: dict[str, Any] = {"crops": len(crops)}
    devices: tuple[Literal["cpu", "cuda"], ...] = ("cpu", "cuda")
    for dev in devices:
        for bs, sort in ((1, True), (6, True), (6, False), (16, True), (32, True)):
            rec = PPOCRRecognizer(device=dev, batch_size=bs, sort_by_ratio=sort)
            rec.load()
            rec.recognize(crops[:8])
            ts = []
            for _ in range(3):
                t0 = time.perf_counter()
                r = rec.recognize(crops)
                ts.append((time.perf_counter() - t0) * 1e3)
            pad = sum(b["size"] * b["width"] for b in r.batches)
            out[f"{dev}_bs{bs}_{'sorted' if sort else 'unsorted'}"] = {
                "total_ms": statistics.median(ts),
                "ms_per_crop": statistics.median(ts) / len(crops),
                "padded_pixels_columns": pad, "batches": len(r.batches)}
    return out


def e7_threads(img: Any) -> dict[str, Any]:
    from document_intelligence.pipeline.dococr import DocOCRConfig, DocOCREngine

    out = {}
    for th in (None, 4, 8, 12, 16, 20, 28):
        eng = DocOCREngine(DocOCRConfig(device="cpu", intra_op_threads=th))
        eng.load()
        eng.ocr_image(img, input_order="BGR")
        rs = [eng.ocr_image(img, input_order="BGR").timings_ms for _ in range(3)]
        out[str(th or "default")] = {k: statistics.median(r[k] for r in rs)
                                     for k in ("det_infer", "rec_infer", "total")}
    return out


def e8_tf32(img: Any, crops: list[Any]) -> dict[str, Any]:
    from document_intelligence.adapters.ocr.ppocr_onnx import PPOCRDetector, PPOCRRecognizer

    out = {}
    for tf32 in (1, 0):
        det = PPOCRDetector(device="cuda", cuda_options={"use_tf32": tf32})
        rec = PPOCRRecognizer(device="cuda", cuda_options={"use_tf32": tf32})
        det.load()
        rec.load()
        x, _ = det.preprocess(img)
        det.infer(x)
        rec.recognize(crops[:8])
        def run_det(d: Any = det, t: Any = x) -> None:
            d.infer(t)

        def run_rec(r: Any = rec) -> None:
            r.recognize(crops)

        out[f"tf32={tf32}"] = {"det_infer_ms": _med(run_det, 10),
                               "rec_all_crops_ms": _med(run_rec, 3)}
    return out


def e9_decode(crops: list[Any]) -> dict[str, Any]:
    from document_intelligence.adapters.ocr.ppocr_onnx import PPOCRRecognizer
    from document_intelligence.ocr.ctc import beam_decode, greedy_decode

    rec = PPOCRRecognizer(device="cuda")
    rec.load()
    probs = [rec.raw_probs([c]) for c in crops]
    t_g = _med(lambda: [greedy_decode(p) for p in probs], 3)
    t_b = _med(lambda: [beam_decode(p, beam=8) for p in probs], 1)
    agree = sum(greedy_decode(p)[0].indices == beam_decode(p, beam=8)[0].indices for p in probs)
    return {"lines": len(probs), "greedy_ms_per_line": t_g / len(probs),
            "beam8_ms_per_line": t_b / len(probs),
            "beam_equals_greedy_lines": agree}


# ------------------------------------------------------------------------------ E10


def e10_ep_placement(img: Any, crops: list[Any], prof_dir: Path) -> dict[str, Any]:
    from document_intelligence.adapters.ocr.ppocr_onnx import PPOCRDetector, PPOCRRecognizer

    prof_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}
    for kind in ("det", "rec"):
        prefix = str(prof_dir / f"ort_{kind}")
        m: Any = (PPOCRDetector(device="cuda", profile_prefix=prefix) if kind == "det"
                  else PPOCRRecognizer(device="cuda", profile_prefix=prefix))
        m.load()
        if kind == "det":
            x, _ = m.preprocess(img)
            for _ in range(3):
                m.infer(x)
        else:
            for _ in range(3):
                m.recognize(crops[:12])
        path = m.end_profiling()
        events = json.loads(Path(path).read_text(encoding="utf-8")) if path else []
        nodes = [e for e in events if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")]
        by_ep: Counter[str] = Counter()
        dur_ep: Counter[str] = Counter()
        op_time: Counter[str] = Counter()
        for e in nodes:
            ep = e.get("args", {}).get("provider", "?")
            by_ep[ep] += 1
            dur_ep[ep] += int(e.get("dur", 0))
            op_time[e.get("args", {}).get("op_name", "?")] += int(e.get("dur", 0))
        memcpy = sum(1 for e in nodes if "Memcpy" in e.get("args", {}).get("op_name", ""))
        out[kind] = {"kernel_events": len(nodes), "events_by_ep": dict(by_ep),
                     "kernel_time_us_by_ep": dict(dur_ep), "memcpy_kernel_events": memcpy,
                     "top_ops_us": op_time.most_common(8),
                     "trace_file": Path(path).name if path else None}
    return out


def run_profile(pages: int = 6, log: Callable[[str], None] = print,
                prof_dir: Path | None = None) -> dict[str, Any]:
    from document_intelligence.evaluation.datasets import REPO_ROOT

    prof_dir = prof_dir or REPO_ROOT / "evaluation" / "reports" / "raw" / "ort_profile"
    pg = _pages(pages)
    big = max(pg, key=lambda p: p[1].shape[0] * p[1].shape[1])[1]
    res: dict[str, Any] = {"pages": [p[0] for p in pg]}
    log("E1 load")
    res["E1_load_cold_process"] = e1_load()
    log("E2 stages")
    res["E2_stages"] = e2_stages(pg)
    log("E3 preprocess")
    res["E3_preprocess"] = e3_preprocess(big)
    log("E4 transfer")
    res["E4_transfer"] = e4_transfer(big)
    log("E5 resolution")
    res["E5_det_resolution"] = e5_resolution()
    crops = _crops(pg)
    log(f"E6 batching ({len(crops)} crops)")
    res["E6_rec_batching"] = e6_batching(crops)
    log("E7 threads")
    res["E7_cpu_threads"] = e7_threads(big)
    log("E8 tf32")
    res["E8_tf32"] = e8_tf32(big, crops)
    log("E9 decode")
    res["E9_decode"] = e9_decode(crops[:120])
    log("E10 EP placement")
    res["E10_ep_placement"] = e10_ep_placement(big, crops, prof_dir)
    return res
