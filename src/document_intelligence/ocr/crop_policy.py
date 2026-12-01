"""Recognition crop policy (EXP-003): how a detected quad becomes the region that is cropped
and resized for the recogniser.

The **output polygon is never changed** — the policy only decides which pixels the recogniser
sees (approval §6, requirement §11 "Recognition용 Crop 영역과 최종 출력 Bounding Polygon을
분리"). Steps, in order:

1. ``rounding`` of the quad corners (emulates integer detector output):
   ``none`` (DocOCR default, float corners), ``round`` / ``floor`` / ``ceil`` (every coordinate),
   ``outward`` (each corner rounded away from the quad centre, i.e. never cuts into the box),
   ``official`` (PaddleOCR/PaddleX behaviour: round + clip to the image, then the crop operator
   casts to int32, re-fits ``cv2.minAreaRect`` and re-orders ``cv2.boxPoints`` —
   ``CropByPolys.get_minarea_rect_crop``; re-implemented from the Apache-2.0 spec, no code
   copied).
2. padding along the quad's own axes: fixed ``pad_x_px`` / ``pad_y_px`` plus text-height
   relative ``pad_x_rel`` / ``pad_y_rel`` (× :func:`text_height`, the quad's short side).
   Negative values shrink. Pixels outside the image come from ``BORDER_REPLICATE`` in the warp.
3. interpolation of the perspective warp (``warp_interp``) and of the recogniser resize
   (``rec_interp``, applied by the recogniser).

The default policy reproduces DocOCR v0.1 exactly (tested bit-for-bit).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    FloatArray = NDArray[np.float64]

Rounding = Literal["none", "round", "floor", "ceil", "outward", "official"]
Interp = Literal["cubic", "linear", "area", "nearest"]


@dataclass(frozen=True)
class CropPolicy:
    rounding: Rounding = "none"
    pad_x_px: float = 0.0
    pad_y_px: float = 0.0
    pad_x_rel: float = 0.0
    pad_y_rel: float = 0.0
    warp_interp: Interp = "cubic"
    rec_interp: Interp = "linear"

    @classmethod
    def from_any(cls, v: CropPolicy | dict[str, Any] | None) -> CropPolicy:
        if v is None:
            return cls()
        if isinstance(v, CropPolicy):
            return v
        return cls(**v)

    @property
    def is_default(self) -> bool:
        return self == CropPolicy()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def apply(self, quad: object, img_w: int, img_h: int) -> FloatArray:
        """Crop quad (TL, TR, BR, BL) for an image of ``img_w`` × ``img_h`` pixels."""
        import numpy as np

        q = np.asarray(quad, dtype=np.float64).reshape(4, 2).copy()
        q = round_quad(q, self.rounding, img_w, img_h)
        if self.pad_x_px or self.pad_y_px or self.pad_x_rel or self.pad_y_rel:
            h = text_height(q)
            px = self.pad_x_px + self.pad_x_rel * h
            py = self.pad_y_px + self.pad_y_rel * h
            q = pad_quad(q, px, py)
        return q


def text_height(q: FloatArray) -> float:
    """Glyph height of a line quad = its short side (mean of the two edge pairs). For a
    horizontal line that is the left/right edge; for a tall box of vertical text (cropped and
    rotated by 90°) it is the top/bottom edge — using the left/right edge there would make the
    "height" the line length (fixed 2026-12-01, EXP-003, test_relative_padding_tall_box)."""
    import numpy as np

    vert = 0.5 * (float(np.linalg.norm(q[3] - q[0])) + float(np.linalg.norm(q[2] - q[1])))
    horz = 0.5 * (float(np.linalg.norm(q[1] - q[0])) + float(np.linalg.norm(q[2] - q[3])))
    return min(vert, horz)


def pad_quad(q: FloatArray, px: float, py: float) -> FloatArray:
    """Move every corner outwards by ``px`` along the top edge direction and ``py`` along the
    left edge direction (negative values shrink)."""
    import numpy as np

    ux = q[1] - q[0]
    ux = ux / max(float(np.linalg.norm(ux)), 1e-9)
    uy = q[3] - q[0]
    uy = uy / max(float(np.linalg.norm(uy)), 1e-9)
    sign = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=np.float64)
    out: FloatArray = q + px * sign[:, :1] * ux + py * sign[:, 1:] * uy
    return out


def round_quad(q: FloatArray, mode: str, img_w: int, img_h: int) -> FloatArray:
    import numpy as np

    if mode == "none":
        return q
    if mode == "round":
        return np.round(q)
    if mode == "floor":
        return np.floor(q)
    if mode == "ceil":
        return np.ceil(q)
    if mode == "outward":
        c = q.mean(axis=0)
        out = q.copy()
        for k in range(2):
            out[:, k] = np.where(q[:, k] < c[k], np.floor(q[:, k]), np.ceil(q[:, k]))
        return out
    if mode == "official":
        return official_crop_quad(q, img_w, img_h)
    raise ValueError(f"unknown rounding mode {mode!r}")


def official_crop_quad(q: FloatArray, img_w: int, img_h: int) -> FloatArray:
    """The quad PaddleOCR's pipeline actually crops for a float detector quad ``q``: DB output
    is rounded and clipped to the image (``DBPostProcess``), the crop operator casts it to
    int32, re-fits the minimum-area rectangle and re-orders its corners
    (``CropByPolys.get_minarea_rect_crop``)."""
    import cv2
    import numpy as np

    r = np.round(q)
    r[:, 0] = np.clip(r[:, 0], 0, img_w)
    r[:, 1] = np.clip(r[:, 1], 0, img_h)
    rect = cv2.minAreaRect(r.astype(np.int32))
    pts = sorted(list(cv2.boxPoints(rect)), key=lambda p: float(p[0]))
    if pts[1][1] > pts[0][1]:
        a, d = 0, 1
    else:
        a, d = 1, 0
    if pts[3][1] > pts[2][1]:
        b, c = 2, 3
    else:
        b, c = 3, 2
    return np.array([pts[a], pts[b], pts[c], pts[d]], dtype=np.float64)
