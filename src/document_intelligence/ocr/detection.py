"""DB (Differentiable Binarization) post-processing: probability map -> text quadrilaterals.

Pipeline for one page (docs/research/TEXT_DETECTION.md §2):

    P (H×W, sigmoid probabilities, model-input resolution)
      │ 1. binarize      B = P > thresh                       (optionally 2×2 dilation)
      │ 2. contours      border following on B (OpenCV findContours, Suzuki–Abe 1985)
      │ 3. shrink box    R = minAreaRect(contour)    -> drop if short side < min_size
      │ 4. score         s = mean(P inside R)        -> drop if s < box_thresh
      │ 5. unclip        R' = offset(R, D),  D = area(R)·unclip_ratio / perimeter(R)
      │ 6. re-fit        R'' = minAreaRect(R')       -> drop if short side < min_size + 2
      ▼ 7. map back      original = (R'' − offset) / scale, clipped to the image

Why unclip: DB is trained to predict a *shrunk* text kernel (Vatti clipping of the label
polygon by D = A(1−r²)/L, r = 0.4). Expanding the detected kernel by the inverse offset
recovers the full text extent; ``unclip_ratio`` 1.5 ≈ the training shrink ratio.

Implemented here: minimum-area rectangle, box score, unclip and the coordinate mapping
(:mod:`document_intelligence.ocr.geometry`). OpenCV is used only for contour tracing
(``findContours``) and polygon rasterisation (``fillPoly``) in the score.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from document_intelligence.ocr.geometry import (
    min_area_rect,
    offset_convex_polygon,
    order_quad,
    unclip_distance,
)

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from document_intelligence.ocr.preprocess import ImageTransform

    F32Array = NDArray[np.float32]
    FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class DBParams:
    thresh: float = 0.3
    box_thresh: float = 0.6
    max_candidates: int = 1000
    unclip_ratio: float = 1.5
    min_size: float = 3.0
    score_mode: Literal["fast", "slow"] = "fast"
    use_dilation: bool = False


@dataclass
class DetectedBox:
    """A text quadrilateral in *original image* pixel coordinates (TL, TR, BR, BL)."""

    quad: FloatArray
    score: float
    # Debug/analysis: the quad before unclip, in model-input coordinates.
    kernel_quad_model: FloatArray | None = None


@dataclass
class DBStats:
    contours: int = 0
    dropped_small: int = 0
    dropped_score: int = 0
    dropped_small_after_unclip: int = 0
    truncated_candidates: int = 0
    kept: int = 0
    timings_ms: dict[str, float] = field(default_factory=dict)


def box_score_fast(prob: F32Array, quad: FloatArray) -> float:
    """Mean probability inside the quadrilateral (rasterised on the axis-aligned bbox crop).

    "fast" = the score polygon is the 4-point min-area rectangle rather than the raw
    contour ("slow"), which matters for curved text only.
    """
    import cv2
    import numpy as np

    h, w = prob.shape[:2]
    xmin = max(0, min(math.floor(float(np.min(quad[:, 0]))), w - 1))
    xmax = max(0, min(math.ceil(float(np.max(quad[:, 0]))), w - 1))
    ymin = max(0, min(math.floor(float(np.min(quad[:, 1]))), h - 1))
    ymax = max(0, min(math.ceil(float(np.max(quad[:, 1]))), h - 1))
    mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
    pts = quad.copy()
    pts[:, 0] -= xmin
    pts[:, 1] -= ymin
    cv2.fillPoly(mask, [pts.astype(np.int32).reshape(-1, 1, 2)], 1)
    region = prob[ymin:ymax + 1, xmin:xmax + 1]
    n = int(mask.sum())
    return float(region[mask.astype(bool)].mean()) if n else 0.0


def box_score_slow(prob: F32Array, contour: FloatArray) -> float:
    """Mean probability inside the raw contour polygon."""
    return box_score_fast(prob, contour)


def binarize(prob: F32Array, params: DBParams) -> NDArray[np.uint8]:
    import cv2
    import numpy as np

    bitmap = (prob > params.thresh).astype(np.uint8)
    if params.use_dilation:
        bitmap = cv2.dilate(bitmap, np.ones((2, 2), np.uint8))
    return bitmap


def find_text_contours(bitmap: NDArray[np.uint8]) -> list[FloatArray]:
    """Outer and inner borders of connected components (``RETR_LIST``) with
    ``CHAIN_APPROX_SIMPLE`` (straight runs compressed to end points)."""
    import cv2
    import numpy as np

    contours, _ = cv2.findContours(bitmap * 255, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return [np.asarray(c, dtype=np.float64).reshape(-1, 2) for c in contours]


def db_postprocess(prob: F32Array, transform: ImageTransform, params: DBParams | None = None,
                   *, stats: DBStats | None = None) -> list[DetectedBox]:
    """Convert one probability map (``H×W`` at model-input resolution) into quads in the
    original image coordinate system described by ``transform``."""
    import time

    params = params or DBParams()
    st = stats if stats is not None else DBStats()
    if prob.ndim != 2:
        raise ValueError(f"expected 2-D probability map, got {prob.shape}")
    map_tf = transform.map_size_to_original(prob.shape[1], prob.shape[0])

    t0 = time.perf_counter()
    bitmap = binarize(prob, params)
    t1 = time.perf_counter()
    contours = find_text_contours(bitmap)
    t2 = time.perf_counter()
    st.contours = len(contours)
    if len(contours) > params.max_candidates:
        st.truncated_candidates = len(contours) - params.max_candidates
        contours = contours[: params.max_candidates]

    boxes: list[DetectedBox] = []
    for c in contours:
        rect, w, h = min_area_rect(c)
        if min(w, h) < params.min_size:
            st.dropped_small += 1
            continue
        kernel = order_quad(rect)
        score = (box_score_fast(prob, kernel) if params.score_mode == "fast"
                 else box_score_slow(prob, c))
        if score < params.box_thresh:
            st.dropped_score += 1
            continue
        d = unclip_distance(kernel, params.unclip_ratio)
        expanded = offset_convex_polygon(kernel, d)
        rect2, w2, h2 = min_area_rect(expanded)
        if min(w2, h2) < params.min_size + 2:
            st.dropped_small_after_unclip += 1
            continue
        quad = order_quad(map_tf.to_original(rect2, clip=True))
        boxes.append(DetectedBox(quad=quad, score=score, kernel_quad_model=kernel))
    t3 = time.perf_counter()
    st.kept = len(boxes)
    st.timings_ms = {"binarize": (t1 - t0) * 1e3, "contours": (t2 - t1) * 1e3,
                     "boxes": (t3 - t2) * 1e3}
    return boxes


def filter_degenerate(boxes: list[DetectedBox], min_side_px: float = 3.0) -> list[DetectedBox]:
    """Drop boxes whose rectified width or height is <= ``min_side_px`` in the original image
    (same rule as PaddleOCR ``filter_tag_det_res``: crops that small cannot be read)."""
    import numpy as np

    out = []
    for b in boxes:
        q = b.quad
        w = int(np.linalg.norm(q[0] - q[1]))
        h = int(np.linalg.norm(q[0] - q[3]))
        if w > min_side_px and h > min_side_px:
            out.append(b)
    return out
