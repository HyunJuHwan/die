"""EXP-003-A: stage-by-stage crop parity against the official PaddleOCR/PaddleX pipeline and
Golden Artifacts (approval §6).

For every page the *same probability map* goes through DocOCR's DB post-processing and the
official ``DBPostProcess`` (in ``.venv-ref``). For every official box the line is then cropped
four ways and recognised by the **same** ONNX recogniser (CPU, batch 1, greedy, so batch
composition and runtime cannot differ):

===================  ===================================================================
``off``              official ``CropByPolys`` crop of the official box (int32 cast, minAreaRect
                     refit, getPerspectiveTransform, INTER_CUBIC, BORDER_REPLICATE)
``emul``             DocOCR ``crop_quad`` of ``official_crop_quad(box)`` (our re-implementation
                     of the official quad handling: Reference Parity candidate)
``same``             DocOCR ``crop_quad`` of the official integer box as is (no refit)
``own``              DocOCR ``crop_quad`` of DocOCR's own float box (matched by IoU)
===================  ===================================================================

Text differences are then attributed: ``off``↔``emul`` = crop implementation residual,
``emul``↔``same`` = int32 cast + minAreaRect refit, ``same``↔``own`` = box coordinates (DB
integer output vs float). Separately: the pipeline's batch-6 text vs batch-1 text of the same
DocOCR crop (batch-composition effect, COMPETITIVE_RESEARCH §9.6), the official rec resize vs
ours on identical crops, and Paddle vs ORT recogniser outputs on identical tensors.

Golden Artifacts (git-ignored ``evaluation/reports/raw/golden/<tag>/page<i>.npz``, manifest with
SHA-256 committed): det input tensor, prob map, DocOCR boxes, official boxes, DocOCR crops, rec
input tensors (batch 1), top-5 rec probabilities per frame (indices + values), greedy texts and
the input image SHA-256 — enough to re-check a Python or C++ implementation stage by stage.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from document_intelligence.evaluation.datasets import REPO_ROOT
from document_intelligence.evaluation.ocr_bench import REF_PY, REF_SCRIPT
from document_intelligence.evaluation.ocr_data import load_samples, sample_image_path

GOLDEN_ROOT = REPO_ROOT / "evaluation" / "reports" / "raw" / "golden"
DATASETS = ("smoke", "doclaynet_en", "kdoc_ko")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def run_crop_parity(pages_per_dataset: int = 3, tag: str = "v02-exp003a",
                    log: Any = print) -> dict[str, Any]:
    import numpy as np
    from PIL import Image

    from document_intelligence.adapters.ocr.ppocr_onnx import PPOCRDetector, PPOCRRecognizer
    from document_intelligence.ocr.crop import crop_quad
    from document_intelligence.ocr.crop_policy import official_crop_quad
    from document_intelligence.ocr.ctc import greedy_decode
    from document_intelligence.ocr.detection import db_postprocess, filter_degenerate
    from document_intelligence.ocr.geometry import polygon_iou
    from document_intelligence.ocr.preprocess import (
        RecResizeSpec,
        ensure_bgr_u8,
        rec_batch_width,
        resize_norm_rec,
    )

    det = PPOCRDetector(device="cpu")
    rec = PPOCRRecognizer(device="cpu", batch_size=6)
    det.load()
    rec.load()
    assert rec.charset is not None  # noqa: S101
    charset = rec.charset
    spec = RecResizeSpec()

    def read1(crops: list[Any]) -> tuple[list[str], list[Any], list[Any]]:
        texts, tensors, probs = [], [], []
        for c in crops:
            bw = rec_batch_width([c], spec)
            t = resize_norm_rec(c, bw, spec)[0][None]
            p = rec.infer(t)
            texts.append(charset.decode_indices(greedy_decode(p)[0].indices))
            tensors.append(t[0])
            probs.append(p[0])
        return texts, tensors, probs

    pages: list[dict[str, Any]] = []
    arrays: dict[str, Any] = {}
    for d in DATASETS:
        for s in load_samples(d)[:pages_per_dataset]:
            with Image.open(sample_image_path(s)) as im:
                bgr = ensure_bgr_u8(im.convert("RGB"))
            tensor, tf = det.preprocess(bgr)
            prob = det.infer(tensor)[0, 0]
            boxes = filter_degenerate(db_postprocess(prob, tf, det.params))
            i = len(pages)
            arrays[f"page{i}_bgr"] = bgr
            arrays[f"page{i}_prob"] = prob
            arrays[f"page{i}_shape"] = np.array([tf.src_h, tf.src_w, tf.scale_y, tf.scale_x])
            arrays[f"page{i}_det_input_ours"] = tensor[0]
            arrays[f"page{i}_ourboxes"] = np.array([b.quad for b in boxes], dtype=np.float32)
            pages.append({"dataset": d, "id": s.id, "bgr": bgr, "tensor": tensor[0],
                          "prob": prob, "boxes": boxes,
                          "image_sha256": _sha(sample_image_path(s).read_bytes())})
    arrays["n_pages"] = np.asarray(len(pages))
    arrays["n_crops"] = np.asarray(0)
    arrays["charset_json"] = np.asarray(json.dumps(list(charset.tokens[1:-1]),
                                                   ensure_ascii=False))
    arrays["rec_probs"] = np.zeros((0, 1, charset.num_classes), dtype=np.float32)
    arrays["rec_batch_ours"] = np.zeros((0, 3, 48, 320), dtype=np.float32)
    arrays["rec_model_name"] = np.asarray("korean_PP-OCRv5_mobile_rec")
    log(f"[crop-parity] {len(pages)} pages -> official components")
    with tempfile.TemporaryDirectory(prefix="docintel-croppar-") as td:
        inp, outp = Path(td) / "in.npz", Path(td) / "out.npz"
        np.savez(inp, **arrays)
        r = subprocess.run(  # noqa: S603 - fixed interpreter + script
            [str(REF_PY), "-I", str(REF_SCRIPT), "components", "--arrays", str(inp),
             "--out", str(outp)], capture_output=True, timeout=3600, check=False)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.decode("utf-8", "replace")[-2000:])
        ref = dict(np.load(outp, allow_pickle=False))

    gdir = GOLDEN_ROOT / tag
    gdir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"tag": tag, "files": {}, "pages": []}
    counts = {"lines": 0, "off_vs_emul_text_diff": 0, "emul_vs_same_text_diff": 0,
              "same_vs_own_text_diff": 0, "off_vs_own_text_diff": 0,
              "off_vs_emul_pixel_equal": 0, "off_vs_emul_shape_equal": 0,
              "no_matching_own_box": 0, "batch6_vs_batch1_text_diff": 0, "own_lines": 0,
              "ourbox_official_crop_vs_ours_text_diff": 0}
    examples: list[dict[str, Any]] = []
    for i, pg in enumerate(pages):
        bgr = pg["bgr"]
        ref_boxes = ref[f"page{i}_boxes"]
        own = [b.quad for b in pg["boxes"]]
        off_c: list[Any] = []
        emul_c: list[Any] = []
        same_c: list[Any] = []
        own_c: list[Any] = []
        h, w = bgr.shape[:2]

        def best_own(box: Any, cands: list[Any] = own) -> Any:
            scores = [polygon_iou(c, box) for c in cands]
            return cands[int(np.argmax(scores))] if cands else None

        for k, rb in enumerate(ref_boxes):
            key = f"page{i}_refcrop{k}"
            if key not in ref:
                continue
            off_c.append(ref[key])
            emul_c.append(crop_quad(bgr, official_crop_quad(rb, w, h)).image)
            same_c.append(crop_quad(bgr, rb).image)
            best = best_own(rb)
            if best is None or polygon_iou(best, rb) < 0.5:
                own_c.append(None)
            else:
                own_c.append(crop_quad(bgr, best).image)
        t_off, _, _ = read1(off_c)
        t_emul, _, _ = read1(emul_c)
        t_same, _, _ = read1(same_c)
        t_own = [read1([c])[0][0] if c is not None else None for c in own_c]
        for k in range(len(off_c)):
            counts["lines"] += 1
            a, e = off_c[k], emul_c[k]
            if a.shape == e.shape:
                counts["off_vs_emul_shape_equal"] += 1
                counts["off_vs_emul_pixel_equal"] += int(bool((a == e).all()))
            counts["off_vs_emul_text_diff"] += int(t_off[k] != t_emul[k])
            counts["emul_vs_same_text_diff"] += int(t_emul[k] != t_same[k])
            if t_own[k] is None:
                counts["no_matching_own_box"] += 1
            else:
                counts["same_vs_own_text_diff"] += int(t_same[k] != t_own[k])
                counts["off_vs_own_text_diff"] += int(t_off[k] != t_own[k])
            if len(examples) < 12 and pg["dataset"] != "kdoc_ko" and t_own[k] is not None \
                    and len({t_off[k], t_emul[k], t_same[k], t_own[k]}) > 1:
                examples.append({"page": pg["id"], "off": t_off[k], "emul": t_emul[k],
                                 "same": t_same[k], "own": t_own[k]})
        # DocOCR's own crops: pipeline batch-6 text vs batch-1 text; official crop operator on
        # our float boxes vs our crop of the same boxes
        crops_own = [crop_quad(bgr, q).image for q in own]
        if crops_own:
            out6 = rec.recognize(crops_own)
            t1, tens1, probs1 = read1(crops_own)
            counts["own_lines"] += len(crops_own)
            counts["batch6_vs_batch1_text_diff"] += sum(
                a != b for a, b in zip(out6.texts_raw, t1, strict=True))
            offo = [ref[f"page{i}_offcrop_ourbox{k}"] for k in range(len(own))
                    if f"page{i}_offcrop_ourbox{k}" in ref]
            if len(offo) == len(own):
                t_offo, _, _ = read1(offo)
                counts["ourbox_official_crop_vs_ours_text_diff"] += sum(
                    a != b for a, b in zip(t_offo, t1, strict=True))
            top_i = [np.argsort(p, axis=-1)[:, -5:][:, ::-1].astype(np.int32) for p in probs1]
            top_v = [np.take_along_axis(p, ti, axis=-1).astype(np.float32)
                     for p, ti in zip(probs1, top_i, strict=True)]
            g: dict[str, Any] = {
                "det_input": pg["tensor"], "prob": pg["prob"],
                "boxes_ours": np.array(own, dtype=np.float64),
                "boxes_official": np.asarray(ref_boxes, dtype=np.float64),
                "texts_greedy_b1": np.asarray(json.dumps(t1, ensure_ascii=False))}
            for k, (c, t, ti, tv) in enumerate(zip(crops_own, tens1, top_i, top_v,
                                                   strict=True)):
                g[f"crop{k}"] = c
                g[f"rec_input{k}"] = t
                g[f"rec_top5_idx{k}"] = ti
                g[f"rec_top5_p{k}"] = tv
            fp = gdir / f"page{i}.npz"
            np.savez_compressed(fp, **g)
            manifest["files"][fp.name] = _sha(fp.read_bytes())
            manifest["pages"].append({"file": fp.name, "dataset": pg["dataset"], "id": pg["id"],
                                      "image_sha256": pg["image_sha256"],
                                      "lines": len(crops_own)})
        log(f"[crop-parity] page {i + 1}/{len(pages)}")
    # rec preprocessing parity on identical crops and Paddle vs ORT on identical tensors were
    # measured by `ocr parity` (OCR_BASELINE_REPORT §4); here we report only the crop stages
    report = {"pages": len(pages), "counts": counts, "examples_non_kdoc": examples,
              "golden": {"dir": str(gdir.relative_to(REPO_ROOT)), **manifest}}
    (gdir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return report


def verify_golden(tag: str = "v02-exp003a") -> dict[str, Any]:
    """Recompute DocOCR's stages for the golden pages and compare with the stored arrays:
    exact equality is expected on the same machine / runtime; differences are reported with
    their maximum absolute value (C++/other runtimes need explicit tolerances)."""
    import numpy as np
    from PIL import Image

    from document_intelligence.adapters.ocr.ppocr_onnx import PPOCRDetector, PPOCRRecognizer
    from document_intelligence.ocr.crop import crop_quad
    from document_intelligence.ocr.ctc import greedy_decode
    from document_intelligence.ocr.detection import db_postprocess, filter_degenerate
    from document_intelligence.ocr.preprocess import (
        RecResizeSpec,
        ensure_bgr_u8,
        rec_batch_width,
        resize_norm_rec,
    )

    gdir = GOLDEN_ROOT / tag
    man = json.loads((gdir / "manifest.json").read_text(encoding="utf-8"))
    det = PPOCRDetector(device="cpu")
    rec = PPOCRRecognizer(device="cpu")
    det.load()
    rec.load()
    assert rec.charset is not None  # noqa: S101
    spec = RecResizeSpec()
    samples = {(d, s.id): s for d in DATASETS for s in load_samples(d)}
    out: dict[str, Any] = {"pages": 0, "file_hash_ok": 0, "det_input_max_abs": 0.0,
                           "prob_max_abs": 0.0, "boxes_max_abs": 0.0, "crops_equal": 0,
                           "crops": 0, "rec_input_max_abs": 0.0, "texts_equal": 0}
    for p in man["pages"]:
        fp = gdir / p["file"]
        out["file_hash_ok"] += int(_sha(fp.read_bytes()) == man["files"][p["file"]])
        g = dict(np.load(fp, allow_pickle=False))
        s = samples[(p["dataset"], p["id"])]
        if _sha(sample_image_path(s).read_bytes()) != p["image_sha256"]:
            raise ValueError(f"input image changed: {p['dataset']}/{p['id']}")
        with Image.open(sample_image_path(s)) as im:
            bgr = ensure_bgr_u8(im.convert("RGB"))
        tensor, tf = det.preprocess(bgr)
        prob = det.infer(tensor)[0, 0]
        boxes = filter_degenerate(db_postprocess(prob, tf, det.params))
        out["pages"] += 1
        out["det_input_max_abs"] = max(out["det_input_max_abs"],
                                       float(np.abs(tensor[0] - g["det_input"]).max()))
        out["prob_max_abs"] = max(out["prob_max_abs"], float(np.abs(prob - g["prob"]).max()))
        bq = np.array([b.quad for b in boxes])
        if bq.shape == g["boxes_ours"].shape:
            out["boxes_max_abs"] = max(out["boxes_max_abs"],
                                       float(np.abs(bq - g["boxes_ours"]).max()))
        else:
            out["boxes_max_abs"] = float("inf")
        texts = json.loads(str(g["texts_greedy_b1"]))
        for k, q in enumerate(g["boxes_ours"]):
            c = crop_quad(bgr, q).image
            out["crops"] += 1
            out["crops_equal"] += int(c.shape == g[f"crop{k}"].shape
                                      and bool((c == g[f"crop{k}"]).all()))
            t = resize_norm_rec(c, rec_batch_width([c], spec), spec)[0]
            if t.shape == g[f"rec_input{k}"].shape:
                out["rec_input_max_abs"] = max(out["rec_input_max_abs"],
                                               float(np.abs(t - g[f"rec_input{k}"]).max()))
            txt = rec.charset.decode_indices(greedy_decode(rec.infer(t[None]))[0].indices)
            out["texts_equal"] += int(txt == texts[k])
    return out
