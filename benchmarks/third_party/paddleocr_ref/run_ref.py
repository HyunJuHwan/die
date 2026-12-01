"""Official PaddleOCR reference runs (benchmark/verification only; never imported by the
product package). Executed with the separate ``.venv-ref`` interpreter:

    .venv-ref\\Scripts\\python -I benchmarks\\third_party\\paddleocr_ref\\run_ref.py pipeline \\
        --images list.json --out ref.jsonl --device cpu
    .venv-ref\\Scripts\\python -I benchmarks\\third_party\\paddleocr_ref\\run_ref.py components \\
        --arrays parity_in.npz --out parity_ref.npz

``pipeline``   PaddleOCR 3.x ``PaddleOCR(...).predict`` with the *same* model names as DocOCR
               (PP-OCRv5_mobile_det + korean/en_PP-OCRv5_mobile_rec), orientation and unwarping
               disabled, otherwise official defaults (Paddle Inference runtime).
``components`` Official PaddleX pre/post-processing operators applied to arrays dumped by
               DocOCR (same input) so each of our re-implementations can be compared 1:1:
               DetResizeForTest+NormalizeImage, DBPostProcess, OCRReisizeNormImg, CTCLabelDecode.

Model files are downloaded by PaddleX from its default official source into
``data/third_party/paddlex_cache`` (git-ignored). No document leaves the machine.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(ROOT / "data" / "third_party" / "paddlex_cache"))
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")


def cmd_pipeline(args: argparse.Namespace) -> int:
    import numpy as np
    from PIL import Image
    from paddleocr import PaddleOCR

    import paddle

    images = json.loads(Path(args.images).read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    ocr = PaddleOCR(
        text_detection_model_name=args.det, text_recognition_model_name=args.rec,
        use_doc_orientation_classify=False, use_doc_unwarping=False,
        use_textline_orientation=False, device=args.device,
        # Paddle 3.3.1 (last Windows wheel on PyPI) crashes in the oneDNN executor on these
        # PIR models ("ConvertPirAttribute2RuntimeAttribute not support"), so oneDNN is off.
        enable_mkldnn=not args.no_mkldnn,
    )
    load_ms = (time.perf_counter() - t0) * 1e3
    meta = {"paddle": paddle.__version__, "load_ms": load_ms, "det": args.det, "rec": args.rec,
            "device": args.device, "mkldnn": not args.no_mkldnn}
    import paddleocr
    import paddlex

    meta["paddleocr"] = paddleocr.__version__
    meta["paddlex"] = paddlex.__version__
    meta["compiled_with_cuda"] = bool(paddle.device.is_compiled_with_cuda())
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"meta": meta}) + "\n")
        for k, item in enumerate(images):
            # BGR array, same pixels DocOCR sees (PIL RGB -> BGR)
            img = np.asarray(Image.open(item["path"]).convert("RGB"))[:, :, ::-1].copy()
            if k == 0:
                ocr.predict(img)  # one un-timed warm-up per dataset (same rule as DocOCR)
            lat = []
            res = None
            for _ in range(args.repeat):
                t = time.perf_counter()
                res = ocr.predict(img)[0]
                lat.append((time.perf_counter() - t) * 1e3)
            assert res is not None
            fh.write(json.dumps({
                "id": item["id"], "latency_ms": lat,
                "polys": [np.asarray(p).tolist() for p in res["rec_polys"]],
                "texts": list(res["rec_texts"]), "scores": [float(s) for s in res["rec_scores"]],
                "dt_polys": [np.asarray(p).tolist() for p in res["dt_polys"]],
            }, ensure_ascii=False) + "\n")
            fh.flush()
        if args.device.startswith("gpu"):
            fh.write(json.dumps({"gpu_memory": {
                "max_memory_allocated_mb": paddle.device.cuda.max_memory_allocated() / 2**20,
                "max_memory_reserved_mb": paddle.device.cuda.max_memory_reserved() / 2**20}})
                + "\n")
    return 0


def cmd_cold(args: argparse.Namespace) -> int:
    """Cold start in this fresh process: import, pipeline construction, first page."""
    t0 = time.perf_counter()
    import numpy as np
    from PIL import Image
    from paddleocr import PaddleOCR

    import paddle

    t1 = time.perf_counter()
    ocr = PaddleOCR(
        text_detection_model_name=args.det, text_recognition_model_name=args.rec,
        use_doc_orientation_classify=False, use_doc_unwarping=False,
        use_textline_orientation=False, device=args.device, enable_mkldnn=not args.no_mkldnn)
    t2 = time.perf_counter()
    img = np.asarray(Image.open(args.image).convert("RGB"))[:, :, ::-1].copy()
    ocr.predict(img)
    t3 = time.perf_counter()
    ocr.predict(img)
    t4 = time.perf_counter()
    print(json.dumps({"import_ms": (t1 - t0) * 1e3, "construct_ms": (t2 - t1) * 1e3,
                      "first_page_ms": (t3 - t2) * 1e3, "second_page_ms": (t4 - t3) * 1e3,
                      "paddle": paddle.__version__,
                      "cuda_build": bool(paddle.device.is_compiled_with_cuda())}))
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    """GPU runtime validation: build flags, device, a real tensor op, raw det/rec inference
    on GPU with memory readings, and the device each predictor actually used."""
    import numpy as np

    import paddle

    out: dict[str, object] = {"paddle": paddle.__version__,
                              "compiled_with_cuda": bool(paddle.device.is_compiled_with_cuda()),
                              "cuda_device_count": paddle.device.cuda.device_count()}
    out["cudnn_version"] = paddle.device.get_cudnn_version()
    paddle.set_device("gpu:0")
    out["device"] = str(paddle.get_device())
    out["device_name"] = paddle.device.cuda.get_device_name(0)
    a = paddle.randn([2048, 2048])
    b = paddle.randn([2048, 2048])
    t0 = time.perf_counter()
    c = paddle.matmul(a, b)
    paddle.device.cuda.synchronize()
    out["matmul_ms"] = (time.perf_counter() - t0) * 1e3
    ref = a.cpu().numpy().astype(np.float64) @ b.cpu().numpy().astype(np.float64)
    out["matmul_max_rel_err_vs_cpu"] = float(np.abs(c.cpu().numpy() - ref).max()
                                             / np.abs(ref).max())
    out["tensor_place"] = str(c.place)
    models = Path(os.environ["PADDLE_PDX_CACHE_HOME"]) / "official_models"
    from paddle import inference

    for name, shape in (("PP-OCRv5_mobile_det", [1, 3, 960, 736]),
                        ("korean_PP-OCRv5_mobile_rec", [6, 3, 48, 320])):
        cfg = inference.Config(str(models / name / "inference.json"),
                               str(models / name / "inference.pdiparams"))
        cfg.enable_use_gpu(256, 0)
        cfg.disable_glog_info()
        pred = inference.create_predictor(cfg)
        x = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
        h = pred.get_input_handle(pred.get_input_names()[0])
        h.reshape(shape)
        h.copy_from_cpu(x)
        pred.run()
        t0 = time.perf_counter()
        for _ in range(5):
            pred.run()
        o = pred.get_output_handle(pred.get_output_names()[0]).copy_to_cpu()
        out[name] = {"use_gpu": bool(cfg.use_gpu()), "gpu_device_id": cfg.gpu_device_id(),
                     "out_shape": list(o.shape),
                     "ms_per_run": (time.perf_counter() - t0) * 1e3 / 5}
    print(json.dumps(out))
    return 0


def cmd_components(args: argparse.Namespace) -> int:
    import numpy as np
    from paddlex.inference.models.text_detection.processors import (
        DBPostProcess,
        DetResizeForTest,
        NormalizeImage,
    )
    from paddlex.inference.models.text_recognition.processors import (
        CTCLabelDecode,
        OCRReisizeNormImg,
    )

    data = np.load(args.arrays, allow_pickle=False)
    out: dict[str, np.ndarray] = {}
    # 1) detection preprocessing on each page image
    resize = DetResizeForTest(limit_side_len=64, limit_type="min", max_side_limit=4000)
    norm = NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225],
                          scale=1.0 / 255, order="hwc")
    n_pages = int(data["n_pages"])
    for i in range(n_pages):
        img = data[f"page{i}_bgr"]
        (r,), (shape,) = resize([img])
        (x,) = norm([r])
        out[f"page{i}_det_input"] = np.ascontiguousarray(x.transpose(2, 0, 1)).astype(np.float32)
        out[f"page{i}_shape"] = np.asarray(shape, dtype=np.float64)
        # 2) DB post-processing on DocOCR's probability map (same tensor for both sides)
        prob = data[f"page{i}_prob"]
        post = DBPostProcess(thresh=0.3, box_thresh=0.6, max_candidates=1000, unclip_ratio=1.5)
        boxes, scores = post([prob[None, None]], [data[f"page{i}_shape"]])  # reads preds[0]
        out[f"page{i}_boxes"] = np.asarray(boxes[0], dtype=np.float64).reshape(-1, 4, 2)
        out[f"page{i}_scores"] = np.asarray(scores[0], dtype=np.float64)
    # 2b) official crop operator (CropByPolys, quad mode) on the official boxes and, when
    #     given, on DocOCR's own float boxes (EXP-003-A crop parity)
    from paddlex.inference.pipelines.components.common.crop_image_regions import CropByPolys

    cropper = CropByPolys(det_box_type="quad")
    for i in range(n_pages):
        img = data[f"page{i}_bgr"]
        ref_boxes = out[f"page{i}_boxes"]
        if len(ref_boxes):
            for k, c in enumerate(cropper(img, [b for b in ref_boxes])):
                out[f"page{i}_refcrop{k}"] = np.ascontiguousarray(c)
        key = f"page{i}_ourboxes"
        if key in data and len(data[key]):
            for k, c in enumerate(cropper(img, [b for b in data[key]])):
                out[f"page{i}_offcrop_ourbox{k}"] = np.ascontiguousarray(c)
    # 3) recognition preprocessing for a list of crops at the batch's max ratio
    rec_norm = OCRReisizeNormImg(rec_image_shape=[3, 48, 320])
    n_crops = int(data["n_crops"])
    crops = [data[f"crop{j}"] for j in range(n_crops)]
    max_ratio = max(320 / 48, *[c.shape[1] / c.shape[0] for c in crops]) if crops else 320 / 48
    for j, c in enumerate(crops):
        out[f"crop{j}_rec_input"] = rec_norm.resize_norm_img(c, max_ratio).astype(np.float32)
    # 4) CTC decoding of DocOCR's raw recogniser outputs with the official decoder
    chars = json.loads(str(data["charset_json"]))
    dec = CTCLabelDecode(character_list=chars, use_space_char=True)
    probs = data["rec_probs"]
    texts, scores = dec([probs])  # the operator reads pred[0]
    out["ctc_texts_json"] = np.asarray(json.dumps(list(texts), ensure_ascii=False))
    out["ctc_scores"] = np.asarray(scores, dtype=np.float64)
    # 5) raw Paddle Inference outputs for DocOCR's *own* input tensors (same weights, same
    #    tensor): isolates runtime / export differences from pre/post-processing.
    models = Path(os.environ["PADDLE_PDX_CACHE_HOME"]) / "official_models"
    if (models / "PP-OCRv5_mobile_det").is_dir():
        det = _predictor(models / "PP-OCRv5_mobile_det")
        for i in range(n_pages):
            out[f"page{i}_paddle_prob"] = _run(det, data[f"page{i}_det_input_ours"][None])
        rec = _predictor(models / str(data["rec_model_name"]))
        out["paddle_rec_probs"] = _run(rec, data["rec_batch_ours"])
    np.savez(args.out, **out)
    return 0


def _predictor(model_dir: Path) -> object:
    from paddle import inference

    cfg = inference.Config(str(model_dir / "inference.json"),
                           str(model_dir / "inference.pdiparams"))
    cfg.disable_gpu()
    cfg.disable_mkldnn()  # see cmd_pipeline: oneDNN path crashes on Windows (paddle 3.3.1)
    cfg.disable_glog_info()
    return inference.create_predictor(cfg)


def _run(pred: object, x: "np.ndarray") -> "np.ndarray":  # noqa: F821
    import numpy as np

    p = pred  # type: ignore[assignment]
    h = p.get_input_handle(p.get_input_names()[0])  # type: ignore[attr-defined]
    h.reshape(list(x.shape))
    h.copy_from_cpu(np.ascontiguousarray(x, dtype=np.float32))
    p.run()  # type: ignore[attr-defined]
    o = p.get_output_handle(p.get_output_names()[0])  # type: ignore[attr-defined]
    return np.asarray(o.copy_to_cpu())


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pipeline")
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--det", default="PP-OCRv5_mobile_det")
    p.add_argument("--rec", default="korean_PP-OCRv5_mobile_rec")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--mkldnn", dest="no_mkldnn", action="store_false",
                   help="enable oneDNN (crashes with paddle 3.3.1 on Windows, see docstring)")
    p.set_defaults(no_mkldnn=True)
    cold = sub.add_parser("cold")
    cold.add_argument("--image", required=True)
    cold.add_argument("--device", default="cpu")
    cold.add_argument("--det", default="PP-OCRv5_mobile_det")
    cold.add_argument("--rec", default="korean_PP-OCRv5_mobile_rec")
    cold.add_argument("--mkldnn", dest="no_mkldnn", action="store_false")
    cold.set_defaults(no_mkldnn=True)
    sub.add_parser("validate")
    c = sub.add_parser("components")
    c.add_argument("--arrays", required=True)
    c.add_argument("--out", required=True)
    args = ap.parse_args()
    return {"pipeline": cmd_pipeline, "components": cmd_components, "cold": cmd_cold,
            "validate": cmd_validate}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
