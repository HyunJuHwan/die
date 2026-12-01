"""Planar geometry for text boxes, implemented directly with numpy.

All points are ``(x, y)`` in image pixel coordinates (origin top-left, y down).

Implemented here (no OpenCV / pyclipper dependency):
* convex hull (Andrew's monotone chain, O(n log n))
* minimum-area enclosing rectangle (rotating calipers over hull edges, O(h))
* shoelace area / perimeter
* convex polygon offset (``unclip``) with exact miter joins
* convex polygon intersection (Sutherland–Hodgman) and IoU
* quadrilateral point ordering (TL, TR, BR, BL)

The OpenCV / pyclipper equivalents are used only in tests as parity oracles
(``tests/unit/test_ocr_geometry.py``).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    FloatArray = NDArray[np.float64]


def as_points(points: object) -> FloatArray:
    """Return an ``(n, 2)`` float64 array (accepts OpenCV ``(n, 1, 2)`` contours)."""
    import numpy as np

    a = np.asarray(points, dtype=np.float64)
    if a.ndim == 3 and a.shape[1] == 1:
        a = a[:, 0, :]
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError(f"expected (n, 2) points, got shape {a.shape}")
    return a


def polygon_area(poly: object, *, signed: bool = False) -> float:
    """Shoelace formula. Positive for counter-clockwise in a y-up frame.

    In image coordinates (y down) a clockwise-on-screen polygon has a *positive* signed area.
    """
    import numpy as np

    p = as_points(poly)
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    s = 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return s if signed else abs(s)


def polygon_perimeter(poly: object) -> float:
    import numpy as np

    p = as_points(poly)
    if len(p) < 2:
        return 0.0
    return float(np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1).sum())


def convex_hull(points: object) -> FloatArray:
    """Andrew's monotone chain. Returns hull vertices in screen-clockwise order
    (positive signed area in image coordinates), without repeating the first point.
    Collinear points on the hull boundary are dropped.
    """
    import numpy as np

    p = as_points(points)
    if len(p) == 0:
        return p
    # Unique points sorted lexicographically by (x, y).
    p = np.unique(p, axis=0)
    if len(p) <= 2:
        return p

    def cross(o: FloatArray, a: FloatArray, b: FloatArray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list[FloatArray] = []
    for pt in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], pt) <= 0:
            lower.pop()
        lower.append(pt)
    upper: list[FloatArray] = []
    for pt in p[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], pt) <= 0:
            upper.pop()
        upper.append(pt)
    hull = np.array(lower[:-1] + upper[:-1], dtype=np.float64)
    # Monotone chain yields counter-clockwise order in a y-up frame, which is clockwise on
    # screen (y down) -> positive signed area in image coordinates.
    return hull


def min_area_rect(points: object) -> tuple[FloatArray, float, float]:
    """Minimum-area enclosing rectangle via rotating calipers.

    Theorem (Freeman & Shapira 1975): the minimum-area enclosing rectangle of a convex polygon
    has one side collinear with a polygon edge. So we test each hull edge direction ``u``
    and its normal ``v``; projecting the hull onto (u, v) gives the rectangle extents.

    Returns ``(corners(4,2), width, height)`` where ``width`` is the extent along the chosen
    edge direction and ``height`` along its normal. Corners are not ordered; use
    :func:`order_quad`.
    """
    import numpy as np

    hull = convex_hull(points)
    if len(hull) == 0:
        raise ValueError("no points")
    if len(hull) == 1:
        return np.repeat(hull, 4, axis=0), 0.0, 0.0
    if len(hull) == 2:
        a, b = hull
        return np.array([a, b, b, a], dtype=np.float64), float(np.linalg.norm(b - a)), 0.0

    edges = np.roll(hull, -1, axis=0) - hull
    lengths = np.linalg.norm(edges, axis=1)
    keep = lengths > 1e-12
    u = edges[keep] / lengths[keep, None]  # (k, 2) unit edge directions
    v = np.stack([-u[:, 1], u[:, 0]], axis=1)  # normals
    pu = hull @ u.T  # (h, k) projections
    pv = hull @ v.T
    w = pu.max(axis=0) - pu.min(axis=0)
    h = pv.max(axis=0) - pv.min(axis=0)
    areas = w * h
    i = int(np.argmin(areas))
    umin, umax = float(np.min(pu[:, i])), float(np.max(pu[:, i]))
    vmin, vmax = float(np.min(pv[:, i])), float(np.max(pv[:, i]))
    ui, vi = u[i], v[i]
    corners = np.array([
        umin * ui + vmin * vi,
        umax * ui + vmin * vi,
        umax * ui + vmax * vi,
        umin * ui + vmax * vi,
    ], dtype=np.float64)
    return corners, float(w[i]), float(h[i])


def order_quad(quad: object) -> FloatArray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left (screen clockwise).

    Robust to rotation: sort by angle around the centroid (clockwise on screen), then rotate
    the cycle so it starts at the point that is "most top-left" along the quad's own top edge.
    """
    import numpy as np

    q = as_points(quad)
    if len(q) != 4:
        raise ValueError("order_quad needs exactly 4 points")
    c = q.mean(axis=0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])  # y down => increasing angle = clockwise
    q = q[np.argsort(ang)]
    # Candidate start points: each rotation of the cycle. Choose the one whose first edge
    # (p0 -> p1) is the most horizontal-and-rightward and whose start is upper-left.
    best, best_key = 0, None
    for s in range(4):
        r = np.roll(q, -s, axis=0)
        top = r[1] - r[0]
        # Prefer: top edge pointing right (dx > 0), small |angle|, start point upper-left.
        angle = abs(math.atan2(float(top[1]), float(top[0])))
        key = (angle > math.pi / 4 + 1e-9, angle, float(r[0][0] + r[0][1]))
        if best_key is None or key < best_key:
            best, best_key = s, key
    return np.roll(q, -best, axis=0)


def offset_convex_polygon(poly: object, distance: float) -> FloatArray:
    """Offset a convex polygon outward by ``distance`` (miter joins).

    Each edge line ``n·x = c`` moves to ``n·x = c + d``; adjacent moved lines are
    intersected to form the new vertices. For a rectangle this equals the minimum-area
    rectangle of the round-joined offset (what DB's pyclipper ``JT_ROUND`` + ``minAreaRect``
    produces), so the DB "unclip → min-area-rect" result is identical up to pyclipper's
    integer rounding.
    """
    import numpy as np

    p = convex_hull(poly)  # enforce convexity + consistent orientation
    n = len(p)
    if n < 3:
        raise ValueError("offset needs a non-degenerate polygon")
    nxt = np.roll(p, -1, axis=0)
    e = nxt - p
    lens = np.linalg.norm(e, axis=1)
    # Outward normal for screen-clockwise order (positive signed area, y down): rotate the
    # edge direction by -90 degrees on screen -> (e_y, -e_x).
    normals = np.stack([e[:, 1], -e[:, 0]], axis=1) / lens[:, None]
    c = np.einsum("ij,ij->i", normals, p) + distance
    out = np.empty_like(p)
    for i in range(n):
        j = (i - 1) % n  # previous edge
        a = np.array([normals[j], normals[i]])
        b = np.array([c[j], c[i]])
        det = float(np.linalg.det(a))
        if abs(det) < 1e-12:  # parallel consecutive edges: just shift the vertex
            out[i] = p[i] + normals[i] * distance
        else:
            out[i] = np.linalg.solve(a, b)
    return out


def unclip_distance(poly: object, ratio: float) -> float:
    """DB unclip offset: D = A * r / L (Liao et al., 2020, eq. 10)."""
    area = polygon_area(poly)
    length = polygon_perimeter(poly)
    return area * ratio / length if length > 0 else 0.0


def clip_convex(subject: object, clipper: object) -> FloatArray:
    """Sutherland–Hodgman: intersection of ``subject`` with a convex ``clipper``."""
    import numpy as np

    out = [tuple(x) for x in as_points(subject)]
    cp = convex_hull(clipper)
    if len(cp) < 3 or len(out) < 3:
        return np.zeros((0, 2))

    def inside(pt: tuple[float, float], a: FloatArray, b: FloatArray) -> bool:
        # Screen-clockwise clipper (positive area): interior is to the right of a->b on
        # screen, i.e. cross >= 0 in the y-down frame.
        return float((b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0])) >= 0

    def intersect(p1: tuple[float, float], p2: tuple[float, float], a: FloatArray,
                  b: FloatArray) -> tuple[float, float]:
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = float(a[0]), float(a[1])
        x4, y4 = float(b[0]), float(b[1])
        den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(den) < 1e-12:
            return p2
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))

    for k in range(len(cp)):
        a, b = cp[k], cp[(k + 1) % len(cp)]
        inp, out = out, []
        if not inp:
            break
        s = inp[-1]
        for e in inp:
            if inside(e, a, b):
                if not inside(s, a, b):
                    out.append(intersect(s, e, a, b))
                out.append(e)
            elif inside(s, a, b):
                out.append(intersect(s, e, a, b))
            s = e
    return np.array(out, dtype=np.float64).reshape(-1, 2)


def polygon_iou(a: object, b: object) -> float:
    """IoU of two convex polygons (quads from detectors are convex)."""
    pa, pb = convex_hull(a), convex_hull(b)
    area_a, area_b = polygon_area(pa), polygon_area(pb)
    if area_a <= 0 or area_b <= 0:
        return 0.0
    inter = clip_convex(pa, pb)
    ia = polygon_area(inter) if len(inter) >= 3 else 0.0
    union = area_a + area_b - ia
    return ia / union if union > 0 else 0.0


def intersection_over_smaller(a: object, b: object) -> float:
    """|A∩B| / min(|A|, |B|): containment measure used for duplicate suppression."""
    pa, pb = convex_hull(a), convex_hull(b)
    area_a, area_b = polygon_area(pa), polygon_area(pb)
    m = min(area_a, area_b)
    if m <= 0:
        return 0.0
    inter = clip_convex(pa, pb)
    return (polygon_area(inter) if len(inter) >= 3 else 0.0) / m


def rect_to_quad(x0: float, y0: float, x1: float, y1: float) -> FloatArray:
    import numpy as np

    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
