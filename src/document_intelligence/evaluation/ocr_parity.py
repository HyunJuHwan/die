"""Component-level parity between DocOCR and the official PaddleOCR/PaddleX implementation.

The *same arrays* go through both implementations, so each difference is attributable to
one component (docs/research/OCR_BASELINE_REPORT.md §4):

=====================  ===========================  ===================================
component              DocOCR                       official (in ``.venv-ref``)
=====================  ===========================  ===================================
det preprocessing      ocr.preprocess               DetResizeForTest + NormalizeImage
network (det / rec)    ONNX Runtime CPU (+ CUDA)    Paddle Inference CPU (same weights)
DB post-processing     ocr.detection.db_postprocess DBPostProcess (pyclipper, cv2)
rec preprocessing      ocr.preprocess.resize_norm_  OCRReisizeNormImg.resize_norm_img
CTC decoding           ocr.ctc.greedy_decode        CTCLabelDecode
=====================  ===========================  ===================================
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from document_intelligence.evaluation.ocr_bench import REF_PY, REF_SCRIPT
from document_intelligence.evaluation.ocr_data import load_samples, sample_image_path


def run_parity(datasets: tuple[str, ...] = ("smoke", "doclaynet_en", "kdoc_ko"),
               pages_per_dataset: int = 3, max_crops: int = 48,
               cuda: bool = True) -> dict[str, Any]:
    import numpy as np
    from PIL import Image

    from document_intelligence.adapters.ocr.ppocr_onnx import PPOCRDetector, PPOCRRecognizer
    from document_intelligence.ocr.crop import crop_quad
    from document_intelligence.ocr.ctc import greedy_decode
    from document_intelligence.ocr.detection import db_postprocess
    from document_intelligence.ocr.geometry import polygon_iou
    from document_intelligence.ocr.preprocess import (
        ImageTransform,
        RecResizeSpec,
        ensure_bgr_u8,
        rec_batch_width,
        resize_norm_rec,
    )

    det = PPOCRDetector(device="cpu")
    rec = PPOCRRecognizer(device="cpu")
    det.load()
    rec.load()
    det_cuda = PPOCRDetector(device="cuda") if cuda else None
    rec_cuda = PPOCRRecognizer(device="cuda") if cuda else None
    arrays: dict[str, Any] = {}
    pages: list[dict[str, Any]] = []
    crops: list[Any] = []
    for d in datasets:
        for s in load_samples(d)[:pages_per_dataset]:
            with Image.open(sample_image_path(s)) as im:
                bgr = ensure_bgr_u8(im.convert("RGB"))
            tensor, tf = det.preprocess(bgr)
            prob = det.infer(tensor)[0, 0]
            i = len(pages)
            arrays[f"page{i}_bgr"] = bgr
            arrays[f"page{i}_det_input_ours"] = tensor[0]
            arrays[f"page{i}_prob"] = prob
            arrays[f"page{i}_shape"] = np.array([tf.src_h, tf.src_w, tf.scale_y, tf.scale_x])
            boxes = db_postprocess(prob, tf, det.params)
            pages.append({"id": s.id, "tf": tf, "boxes": boxes, "prob": prob, "tensor": tensor})
            for b in boxes:
                if len(crops) < max_crops:
                    crops.append(crop_quad(bgr, b.quad).image)
    arrays["n_pages"] = np.asarray(len(pages))
    arrays["n_crops"] = np.asarray(len(crops))
    for j, c in enumerate(crops):
        arrays[f"crop{j}"] = c
    spec = RecResizeSpec()
    bw = rec_batch_width(crops, spec)
    batch = np.stack([resize_norm_rec(c, bw, spec)[0] for c in crops])
    probs = rec.infer(batch)
    assert rec.charset is not None  # noqa: S101 - loaded above
    arrays["rec_batch_ours"] = batch
    arrays["rec_probs"] = probs
    arrays["charset_json"] = np.asarray(json.dumps(list(rec.charset.tokens[1:-1]),
                                                   ensure_ascii=False))
    arrays["rec_model_name"] = np.asarray("korean_PP-OCRv5_mobile_rec")

    with tempfile.TemporaryDirectory(prefix="docintel-parity-") as td:
        inp, outp = Path(td) / "in.npz", Path(td) / "out.npz"
        np.savez(inp, **arrays)
        r = subprocess.run(  # noqa: S603 - fixed interpreter + script
            [str(REF_PY), "-I", str(REF_SCRIPT), "components", "--arrays", str(inp),
             "--out", str(outp)], capture_output=True, timeout=1800, check=False)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.decode("utf-8", "replace")[-2000:])
        ref = dict(np.load(outp, allow_pickle=False))

    report: dict[str, Any] = {"pages": [], "crops": len(crops)}
    for i, p in enumerate(pages):
        ours_in = p["tensor"][0]
        ref_in = ref[f"page{i}_det_input"]
        same_shape = ours_in.shape == ref_in.shape
        row: dict[str, Any] = {"id": p["id"], "det_input_shape": list(ours_in.shape),
                               "det_input_same_shape": same_shape,
                               "det_input_max_abs_diff": float(np.abs(ours_in - ref_in).max())
                               if same_shape else None}
        # DB post-processing on the identical probability map
        ref_boxes = ref[f"page{i}_boxes"]
        ours = [b.quad for b in p["boxes"]]
        ious, corner = [], []
        for rb in ref_boxes:
            if not ours:
                continue
            best = max(ours, key=lambda q: polygon_iou(q, rb))
            ious.append(polygon_iou(best, rb))
            # compare as point sets (orderings differ between implementations)
            dists = [min(float(np.linalg.norm(pt - q)) for q in best) for pt in rb]
            corner.append(max(dists))
        # Hypothesis test: are the residual differences caused by pyclipper's integer
        # coordinates (kernel truncated to int before the offset, int output) and the final
        # rounding? Emulate exactly those two steps and re-compare.
        emu = _int_emulation(p["prob"], p["tf"], det.params)
        e_ious = [max((polygon_iou(q, rb) for q in emu), default=0.0) for rb in ref_boxes]
        row["db_int_emulation_mean_iou"] = float(np.mean(e_ious)) if e_ious else None
        row["db_int_emulation_min_iou"] = float(np.min(e_ious)) if e_ious else None
        row["db_boxes_ours"] = len(ours)
        row["db_boxes_ref"] = len(ref_boxes)
        row["db_mean_iou"] = float(np.mean(ious)) if ious else None
        row["db_min_iou"] = float(np.min(ious)) if ious else None
        row["db_max_corner_px"] = float(np.max(corner)) if corner else None
        row["db_corner_px_p50"] = float(np.median(corner)) if corner else None
        if f"page{i}_paddle_prob" in ref:
            pp = ref[f"page{i}_paddle_prob"][0, 0]
            row["prob_ort_cpu_vs_paddle_max_abs"] = float(np.abs(pp - p["prob"]).max())
            row["prob_ort_cpu_vs_paddle_mean_abs"] = float(np.abs(pp - p["prob"]).mean())
            # Does the runtime difference change the final boxes?
            page_tf: ImageTransform = p["tf"]
            pb = db_postprocess(pp.astype(np.float32), page_tf, det.params)
            row["boxes_from_paddle_prob"] = len(pb)
            row["boxes_paddle_vs_ort_mean_iou"] = float(np.mean([
                max((polygon_iou(a.quad, b.quad) for b in p["boxes"]), default=0.0)
                for a in pb])) if pb else None
        if det_cuda is not None:
            pc = det_cuda.infer(p["tensor"])[0, 0]
            row["prob_ort_cuda_vs_cpu_max_abs"] = float(np.abs(pc - p["prob"]).max())
        report["pages"].append(row)

    # recognition preprocessing (each crop at the batch's ratio) and CTC decoding
    diffs = []
    for j, c in enumerate(crops):
        ref_t = ref[f"crop{j}_rec_input"]
        ours_t = resize_norm_rec(c, ref_t.shape[2], spec)[0]
        diffs.append(float(np.abs(ours_t - ref_t).max()) if ours_t.shape == ref_t.shape
                     else float("inf"))
    report["rec_input_max_abs_diff"] = max(diffs) if diffs else None
    ours_dec = greedy_decode(probs)
    texts_ours = [rec.charset.decode_indices(h.indices) for h in ours_dec]
    texts_ref = json.loads(str(ref["ctc_texts_json"]))
    report["ctc_text_equal"] = sum(a == b for a, b in zip(texts_ours, texts_ref, strict=True))
    report["ctc_score_max_abs_diff"] = float(np.max(np.abs(
        np.array([h.mean_conf for h in ours_dec]) - ref["ctc_scores"]))) if crops else None
    if "paddle_rec_probs" in ref:
        pr = ref["paddle_rec_probs"]
        report["rec_probs_ort_cpu_vs_paddle_max_abs"] = float(np.abs(pr - probs).max())
        dec_p = greedy_decode(pr.astype(np.float32))
        report["rec_text_equal_paddle_vs_ort"] = sum(
            a.indices == b.indices for a, b in zip(dec_p, ours_dec, strict=True))
    if rec_cuda is not None:
        pc = rec_cuda.infer(batch)
        report["rec_probs_ort_cuda_vs_cpu_max_abs"] = float(np.abs(pc - probs).max())
        report["rec_text_equal_cuda_vs_cpu"] = sum(
            a.indices == b.indices for a, b in zip(greedy_decode(pc), ours_dec, strict=True))
    return report


def _int_emulation(prob: Any, tf: Any, params: Any) -> list[Any]:
    """DB post-processing with PaddleX's integer behaviour emulated (analysis only):
    kernel corners truncated to int (pyclipper converts float paths to integers), round-joined
    offset approximated by a 64-gon Minkowski sum, offset vertices rounded to int (pyclipper
    output), final coordinates rounded to int."""
    import numpy as np

    from document_intelligence.ocr.detection import binarize, box_score_fast, find_text_contours
    from document_intelligence.ocr.geometry import min_area_rect, order_quad, unclip_distance

    out = []
    ang = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    circle = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    sx, sy = tf.src_w / prob.shape[1], tf.src_h / prob.shape[0]
    for c in find_text_contours(binarize(prob, params))[: params.max_candidates]:
        rect, w, h = min_area_rect(c)
        if min(w, h) < params.min_size:
            continue
        k = order_quad(rect)
        if box_score_fast(prob, k) < params.box_thresh:
            continue
        d = unclip_distance(k, params.unclip_ratio)
        ki = np.trunc(k)
        expanded = np.round((ki[:, None, :] + d * circle[None]).reshape(-1, 2))
        r2, w2, h2 = min_area_rect(expanded)
        if min(w2, h2) < params.min_size + 2:
            continue
        q = order_quad(r2)
        q[:, 0] = np.clip(np.round(q[:, 0] * sx), 0, tf.src_w)
        q[:, 1] = np.clip(np.round(q[:, 1] * sy), 0, tf.src_h)
        out.append(q)
    return out
