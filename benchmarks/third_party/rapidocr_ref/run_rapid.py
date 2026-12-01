"""RapidOCR 3.x runs for comparison (benchmark only; ``.venv-rapid`` interpreter; never
imported by the product package).

Same-condition mode (default): RapidOCR is given DocOCR's **own** PP-OCRv5 ONNX files and the
dictionary extracted from the same ``inference.yml``, and its pre/post-processing parameters
are aligned with DocOCR / the official PaddleOCR pipeline (see ``SAME_CONDITION``). The only
remaining differences are RapidOCR's implementation of pre/post-processing and its default
ORT session options — which is exactly what this comparison is meant to expose.

    .venv-rapid\\Scripts\\python -I benchmarks\\third_party\\rapidocr_ref\\run_rapid.py \\
        --images list.json --out out.jsonl --det models\\...\\inference.onnx \\
        --rec models\\...\\inference.onnx --keys keys.txt --repeat 3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def same_condition(det: str, rec: str, keys: str) -> dict[str, object]:
    return {
        # no classifier, no text-score filter, no extra image pre-resizing / padding
        "Global.use_cls": False, "Global.text_score": 0.0,
        "Global.min_side_len": 1, "Global.max_side_len": 100000,
        "Global.use_vertical_padding": False,
        # detection: official PaddleX OCR pipeline settings (= DocOCR defaults)
        "Det.model_path": det, "Det.limit_type": "min", "Det.limit_side_len": 64,
        "Det.mean": [0.485, 0.456, 0.406], "Det.std": [0.229, 0.224, 0.225],
        "Det.thresh": 0.3, "Det.box_thresh": 0.6, "Det.unclip_ratio": 1.5,
        "Det.use_dilation": False, "Det.score_mode": "fast",
        # recognition: same weights + dictionary, batch 6, input height 48
        "Rec.model_path": rec, "Rec.rec_keys_path": keys, "Rec.rec_batch_num": 6,
        "Rec.rec_img_shape": [3, 48, 320],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--det", required=True)
    ap.add_argument("--rec", required=True)
    ap.add_argument("--keys", required=True)
    ap.add_argument("--repeat", type=int, default=3)
    args = ap.parse_args()

    import numpy as np
    import onnxruntime
    import rapidocr
    from PIL import Image
    from rapidocr import RapidOCR

    t0 = time.perf_counter()
    engine = RapidOCR(params=same_condition(args.det, args.rec, args.keys))
    load_ms = (time.perf_counter() - t0) * 1e3
    images = json.loads(Path(args.images).read_text(encoding="utf-8"))
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"meta": {"rapidocr": rapidocr.__version__ if hasattr(
            rapidocr, "__version__") else "?", "onnxruntime": onnxruntime.__version__,
            "load_ms": load_ms, "mode": "same_condition"}}) + "\n")
        for k, item in enumerate(images):
            img = np.asarray(Image.open(item["path"]).convert("RGB"))[:, :, ::-1].copy()  # BGR
            if k == 0:
                engine(img)  # one un-timed warm-up per dataset
            lat, res = [], None
            for _ in range(args.repeat):
                t = time.perf_counter()
                res = engine(img)
                lat.append((time.perf_counter() - t) * 1e3)
            assert res is not None  # noqa: S101
            boxes = [] if res.boxes is None else np.asarray(res.boxes).tolist()
            el = list(res.elapse_list) if hasattr(res, "elapse_list") else []
            fh.write(json.dumps({
                "id": item["id"], "latency_ms": lat, "polys": boxes,
                "texts": list(res.txts or []), "scores": [float(s) for s in (res.scores or [])],
                "elapse_s": el}, ensure_ascii=False) + "\n")
            fh.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
