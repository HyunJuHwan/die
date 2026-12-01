"""Text-line cropping: quadrilateral -> rectified, upright crop.

For a detected quad ``TL, TR, BR, BL`` we

1. choose the output size from the quad's edge lengths
   (``W = max(|TL−TR|, |BL−BR|)``, ``H = max(|TL−BL|, |TR−BR|)``),
2. solve the 3×3 homography ``M`` mapping the quad to the rectangle ``[0,W]×[0,H]``
   (direct linear transform, 8 unknowns, :func:`homography_from_quad`),
3. warp with ``M`` (OpenCV ``warpPerspective`` as the resampler, bicubic, replicate border),
4. rotate tall crops by 90° (``H / W >= 1.5``): the recogniser reads horizontal lines only,
   so vertical text and lines detected at ~90° are turned upright.

The inverse homography maps crop pixels (e.g. CTC character positions) back to the page.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    U8Array = NDArray[np.uint8]
    FloatArray = NDArray[np.float64]

VERTICAL_RATIO = 1.5


def homography_from_quad(src: object, dst: object) -> FloatArray:
    """Solve ``dst ~ M · src`` for 4 point pairs (DLT with ``M[2,2] = 1``).

    For each pair (x, y) -> (u, v):
        u = (m0 x + m1 y + m2) / (m6 x + m7 y + 1)
        v = (m3 x + m4 y + m5) / (m6 x + m7 y + 1)
    which is linear in m0..m7 after multiplying out -> an 8×8 system.
    """
    import numpy as np

    s = np.asarray(src, dtype=np.float64).reshape(4, 2)
    d = np.asarray(dst, dtype=np.float64).reshape(4, 2)
    a = np.zeros((8, 8))
    b = np.zeros(8)
    for i, ((x, y), (u, v)) in enumerate(zip(s, d, strict=True)):
        a[2 * i] = [x, y, 1, 0, 0, 0, -u * x, -u * y]
        a[2 * i + 1] = [0, 0, 0, x, y, 1, -v * x, -v * y]
        b[2 * i], b[2 * i + 1] = u, v
    m = np.linalg.solve(a, b)
    return np.append(m, 1.0).reshape(3, 3)


def apply_homography(m: FloatArray, points: object) -> FloatArray:
    import numpy as np

    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    ph = np.hstack([p, np.ones((len(p), 1))]) @ m.T
    return ph[:, :2] / ph[:, 2:3]


@dataclass
class TextCrop:
    image: U8Array  # upright BGR crop
    quad: FloatArray  # source quad in page coordinates (TL, TR, BR, BL)
    homography: FloatArray  # page -> crop (before the optional 90° rotation)
    rotated90: bool  # crop was rotated counter-clockwise by 90°
    width: int  # rectified size before rotation
    height: int

    def crop_to_page(self, points: object) -> FloatArray:
        """Map points in the (possibly rotated) crop back to page coordinates."""
        import numpy as np

        p = np.asarray(points, dtype=np.float64).reshape(-1, 2).copy()
        if self.rotated90:
            # np.rot90 (CCW): crop (x', y') <- rectified (x = W - 1 - y', y = x')
            x = self.width - 1 - p[:, 1]
            y = p[:, 0]
            p = np.stack([x, y], axis=1)
        return apply_homography(np.linalg.inv(self.homography), p)


def crop_quad(image: U8Array, quad: object, *, vertical_ratio: float = VERTICAL_RATIO,
              interpolation: str = "cubic") -> TextCrop:
    import cv2
    import numpy as np

    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    w = int(max(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[3] - q[2])))
    h = int(max(np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2])))
    w, h = max(w, 1), max(h, 1)
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
    m = homography_from_quad(q, dst)
    flag = {"cubic": cv2.INTER_CUBIC, "linear": cv2.INTER_LINEAR, "area": cv2.INTER_AREA,
            "nearest": cv2.INTER_NEAREST}[interpolation]
    out = cv2.warpPerspective(image, m, (w, h), flags=flag, borderMode=cv2.BORDER_REPLICATE)
    rotated = h / w >= vertical_ratio
    if rotated:
        out = np.ascontiguousarray(np.rot90(out))
    return TextCrop(image=out, quad=q, homography=m, rotated90=rotated, width=w, height=h)
