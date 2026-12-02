"""Image preprocessing for detection / recognition models and coordinate transforms.

Every resize records an :class:`ImageTransform` so detector output (in model-input pixels)
can be mapped back to the original image exactly (and original points mapped forward for
debugging / ground-truth overlays).

Conventions
-----------
* Images are ``uint8`` arrays, ``HxWx3``, **BGR** channel order (PP-OCR models were trained
  with OpenCV-decoded BGR images; ``inference.yml``: ``DecodeImage: img_mode: BGR``).
* Coordinates are pixel coordinates with the origin at the top-left corner of the top-left
  pixel; a point ``x`` in the source maps to ``x * sx`` in the resized image (the convention
  ``cv2.resize`` uses for its corner-aligned scale factor ``dst_w / src_w``).

The PP-OCR normalisation quirk is reproduced on purpose: the ImageNet RGB mean/std are
applied to channels in **BGR** order (``NormalizeImage`` in ``inference.yml`` runs after the
BGR decode). Changing it would change the model input distribution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    U8Array = NDArray[np.uint8]
    F32Array = NDArray[np.float32]
    FloatArray = NDArray[np.float64]

LimitType = Literal["max", "min", "resize_long"]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------- color / layout


def ensure_bgr_u8(image: object, *, input_order: Literal["RGB", "BGR"] = "RGB") -> U8Array:
    """Accept a PIL image or an ``HxW`` / ``HxWx3`` / ``HxWx4`` uint8 array and return a
    contiguous BGR ``HxWx3`` uint8 array.

    ``input_order`` describes array inputs (PIL images are always RGB).
    """
    import numpy as np

    order = input_order
    if hasattr(image, "convert") and hasattr(image, "size"):  # PIL.Image without importing PIL
        image = np.asarray(image.convert("RGB"))
        order = "RGB"
    a = np.asarray(image)
    if a.dtype != np.uint8:
        raise TypeError(f"expected uint8 image, got {a.dtype}")
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, axis=2)
    elif a.ndim == 3 and a.shape[2] == 4:
        a = a[:, :, :3]
    elif not (a.ndim == 3 and a.shape[2] == 3):
        raise ValueError(f"unsupported image shape {a.shape}")
    if order == "RGB":
        a = a[:, :, ::-1]
    return np.ascontiguousarray(a)


def bgr_to_rgb(image: U8Array) -> U8Array:
    import numpy as np

    return np.ascontiguousarray(image[:, :, ::-1])


# ------------------------------------------------------------------ coordinate transform


@dataclass(frozen=True)
class ImageTransform:
    """Axis-aligned scale + offset mapping ``original -> model input``.

    ``model = original * scale + offset``. Detection uses independent x/y scales (PP-OCR
    rounds each side to a multiple of 32 separately); recognition uses one scale plus
    right padding.
    """

    src_w: int
    src_h: int
    dst_w: int
    dst_h: int
    scale_x: float
    scale_y: float
    offset_x: float = 0.0
    offset_y: float = 0.0

    def to_model(self, points: object) -> FloatArray:
        import numpy as np

        p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        return np.stack([p[:, 0] * self.scale_x + self.offset_x,
                         p[:, 1] * self.scale_y + self.offset_y], axis=1)

    def to_original(self, points: object, *, clip: bool = True) -> FloatArray:
        import numpy as np

        p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        out = np.stack([(p[:, 0] - self.offset_x) / self.scale_x,
                        (p[:, 1] - self.offset_y) / self.scale_y], axis=1)
        if clip:
            out[:, 0] = np.clip(out[:, 0], 0, self.src_w)
            out[:, 1] = np.clip(out[:, 1], 0, self.src_h)
        return out

    def map_size_to_original(self, map_w: int, map_h: int) -> ImageTransform:
        """Transform for a model *output* map whose size differs from the model input
        (e.g. a stride-4 feature map). DB outputs a full-resolution map, so this is the
        identity there, but the function keeps the pipeline honest for other detectors.
        """
        fx, fy = map_w / self.dst_w, map_h / self.dst_h
        return ImageTransform(self.src_w, self.src_h, map_w, map_h, self.scale_x * fx,
                              self.scale_y * fy, self.offset_x * fx, self.offset_y * fy)


# ------------------------------------------------------------------------- detection


def det_target_size(h: int, w: int, *, limit_side_len: int, limit_type: LimitType,
                    max_side_limit: int = 4000, multiple: int = 32) -> tuple[int, int]:
    """Target (h, w) for the DB detector input.

    Same sizing rule as PaddleX ``DetResizeForTest`` type0 (Apache-2.0, behaviour
    re-implemented, see docs/research/TEXT_DETECTION.md):

    * ``max``: shrink so the long side <= limit; ``min``: enlarge so the short side >= limit;
      ``resize_long``: scale the long side to exactly the limit.
    * then cap the long side at ``max_side_limit``;
    * round each side independently to the nearest multiple of 32 (min 32) because the
      backbone downsamples by 32 and the FPN upsamples back.
    """
    if h <= 0 or w <= 0:
        raise ValueError("empty image")
    if limit_type == "max":
        ratio = limit_side_len / max(h, w) if max(h, w) > limit_side_len else 1.0
    elif limit_type == "min":
        ratio = limit_side_len / min(h, w) if min(h, w) < limit_side_len else 1.0
    elif limit_type == "resize_long":
        ratio = limit_side_len / max(h, w)
    else:
        raise ValueError(f"unknown limit_type {limit_type}")
    rh, rw = int(h * ratio), int(w * ratio)
    if max(rh, rw) > max_side_limit:
        r2 = max_side_limit / max(rh, rw)
        rh, rw = int(rh * r2), int(rw * r2)
    rh = max(int(round(rh / multiple) * multiple), multiple)
    rw = max(int(round(rw / multiple) * multiple), multiple)
    return rh, rw


def resize_for_detection(image: U8Array, *, limit_side_len: int = 64,
                         limit_type: LimitType = "min", max_side_limit: int = 4000
                         ) -> tuple[U8Array, ImageTransform]:
    import cv2

    h, w = image.shape[:2]
    th, tw = det_target_size(h, w, limit_side_len=limit_side_len, limit_type=limit_type,
                             max_side_limit=max_side_limit)
    resized = image if (th, tw) == (h, w) else cv2.resize(image, (tw, th),
                                                          interpolation=cv2.INTER_LINEAR)
    return resized, ImageTransform(w, h, tw, th, tw / w, th / h)


def normalize_to_chw(image: U8Array, mean: tuple[float, float, float] = IMAGENET_MEAN,
                     std: tuple[float, float, float] = IMAGENET_STD, scale: float = 1 / 255.0
                     ) -> F32Array:
    """``(x * scale - mean) / std`` per channel, HWC uint8 -> CHW float32.

    Implemented as one fused affine ``x * a + b`` (a = scale/std, b = -mean/std) to avoid
    two full-size temporaries; the transpose is done on the uint8 array first (1 byte per
    element instead of 4) and the float conversion writes the contiguous CHW result once.
    """
    import numpy as np

    a = (np.float32(scale) / np.asarray(std, dtype=np.float32)).reshape(3, 1, 1)
    b = (-np.asarray(mean, dtype=np.float32) / np.asarray(std, dtype=np.float32)
         ).reshape(3, 1, 1)
    chw: F32Array = np.ascontiguousarray(image.transpose(2, 0, 1)).astype(np.float32)
    np.multiply(chw, a, out=chw)
    np.add(chw, b, out=chw)
    return chw


def denormalize_chw(tensor: F32Array, mean: tuple[float, float, float] = IMAGENET_MEAN,
                    std: tuple[float, float, float] = IMAGENET_STD, scale: float = 1 / 255.0
                    ) -> U8Array:
    """Inverse of :func:`normalize_to_chw` (debug visualisation of the model input)."""
    import numpy as np

    m = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
    s = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)
    x = (tensor.astype(np.float32) * s + m) / np.float32(scale)
    return np.ascontiguousarray(np.clip(np.rint(x), 0, 255).astype(np.uint8).transpose(1, 2, 0))


def to_batch(chw: F32Array) -> F32Array:
    """``CHW`` -> ``1xCxHxW`` without copying."""
    return chw[None, ...]


# ----------------------------------------------------------------------- recognition


@dataclass(frozen=True)
class RecResizeSpec:
    height: int = 48
    min_width: int = 320  # PP-OCR rec_image_shape [3, 48, 320]: lower bound for max_wh_ratio
    max_width: int = 3200  # PaddleX OCRReisizeNormImg.max_imgW
    interpolation: str = "linear"  # cv2 resize: linear (PaddleX default) | area | cubic | nearest


def rec_batch_width(crops: list[U8Array], spec: RecResizeSpec) -> int:
    """Common padded width for a batch: ``height * max(min_ratio, max crop ratio)``."""
    ratio = spec.min_width / spec.height
    for c in crops:
        h, w = c.shape[:2]
        ratio = max(ratio, w / max(h, 1))
    return min(int(spec.height * ratio), spec.max_width)


def bucket_width(width: int, bucket: int, spec: RecResizeSpec) -> int:
    """EXP-005/006 width bucketing: round a batch width up to a multiple of ``bucket`` px
    (never above ``spec.max_width``); ``bucket <= 0`` keeps the width (default)."""
    if bucket <= 0 or width >= spec.max_width:
        return width
    return min(-(-width // bucket) * bucket, spec.max_width)


def resize_norm_rec(crop: U8Array, batch_width: int, spec: RecResizeSpec
                    ) -> tuple[F32Array, int, ImageTransform]:
    """Resize a text-line crop to height ``spec.height`` keeping aspect ratio, normalise to
    ``[-1, 1]`` and right-pad with 0 (= mid grey after normalisation) to ``batch_width``.

    Returns ``(chw, valid_width, transform)``; ``valid_width`` is the un-padded width, used to
    map CTC frames back to crop x-coordinates.
    """
    import cv2
    import numpy as np

    h, w = crop.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("empty crop")
    if batch_width >= spec.max_width and math.ceil(spec.height * w / h) > batch_width:
        # NOTE PaddleX squashes *every* crop of such a batch to max_width; we squash only the
        # crop that exceeds it (documented deviation, TEXT_RECOGNITION.md §5).
        rw = batch_width  # extremely long line: squash to the cap (PaddleX behaviour)
    else:
        rw = min(math.ceil(spec.height * w / h), batch_width)
    rw = max(rw, 1)
    flag = {"linear": cv2.INTER_LINEAR, "area": cv2.INTER_AREA, "cubic": cv2.INTER_CUBIC,
            "nearest": cv2.INTER_NEAREST}[spec.interpolation]
    resized = cv2.resize(crop, (rw, spec.height), interpolation=flag)
    out = np.zeros((3, spec.height, batch_width), dtype=np.float32)
    chw = resized.transpose(2, 0, 1).astype(np.float32)
    chw *= np.float32(2.0 / 255.0)
    chw -= np.float32(1.0)
    out[:, :, :rw] = chw
    return out, rw, ImageTransform(w, h, rw, spec.height, rw / w, spec.height / h)
