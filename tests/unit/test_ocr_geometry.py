"""Geometry primitives of the DocOCR core (hull, min-area rect, unclip, IoU, quad order)."""

import math

import pytest

np = pytest.importorskip("numpy")

from document_intelligence.ocr.geometry import (  # noqa: E402
    clip_convex,
    convex_hull,
    intersection_over_smaller,
    min_area_rect,
    offset_convex_polygon,
    order_quad,
    polygon_area,
    polygon_iou,
    polygon_perimeter,
    rect_to_quad,
    unclip_distance,
)


def rotated_rect(cx: float, cy: float, w: float, h: float, deg: float) -> "np.ndarray":
    t = math.radians(deg)
    u = np.array([math.cos(t), math.sin(t)])
    v = np.array([-math.sin(t), math.cos(t)])
    c = np.array([cx, cy])
    return np.array([c - u * w / 2 - v * h / 2, c + u * w / 2 - v * h / 2,
                     c + u * w / 2 + v * h / 2, c - u * w / 2 + v * h / 2])


def test_area_perimeter_hand_computed() -> None:
    sq = rect_to_quad(0, 0, 4, 3)
    assert polygon_area(sq) == pytest.approx(12.0)
    assert polygon_perimeter(sq) == pytest.approx(14.0)
    # Screen-clockwise (TL, TR, BR, BL in y-down coordinates) => positive signed area.
    assert polygon_area(sq, signed=True) == pytest.approx(12.0)


def test_convex_hull_removes_interior_and_collinear_points() -> None:
    pts = [(0, 0), (2, 0), (4, 0), (4, 4), (0, 4), (1, 1), (2, 2), (3, 1)]
    hull = convex_hull(pts)
    assert {tuple(p) for p in hull} == {(0, 0), (4, 0), (4, 4), (0, 4)}
    assert polygon_area(hull, signed=True) > 0


@pytest.mark.parametrize("deg", [0, 7.5, 30, 45, 63, 89.9, 90, 135])
def test_min_area_rect_recovers_rotated_rectangle(deg: float) -> None:
    rng = np.random.default_rng(0)
    r = rotated_rect(100, 50, 80, 20, deg)
    # rectangle corners + random interior points (convex combinations)
    w = rng.dirichlet(np.ones(4), size=200)
    pts = np.vstack([r, w @ r])
    corners, a, b = min_area_rect(pts)
    assert a * b == pytest.approx(80 * 20, rel=1e-9)
    assert sorted([a, b]) == pytest.approx([20, 80], rel=1e-9)
    assert polygon_iou(corners, r) == pytest.approx(1.0, abs=1e-9)


def test_min_area_rect_matches_opencv_on_random_sets() -> None:
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(1)
    for _ in range(200):
        pts = rng.normal(size=(rng.integers(3, 40), 2)) * rng.uniform(1, 50, size=2) \
            + rng.uniform(0, 500, size=2)
        _, a, b = min_area_rect(pts)
        (_, _), (cw, ch), _ = cv2.minAreaRect(pts.astype(np.float32))
        assert a * b == pytest.approx(cw * ch, rel=1e-3, abs=1e-3)


def test_offset_rectangle_is_exact_expansion() -> None:
    for deg in (0, 17, 45, 90):
        r = rotated_rect(0, 0, 40, 10, deg)
        out = offset_convex_polygon(r, 3.0)
        _, a, b = min_area_rect(out)
        assert sorted([a, b]) == pytest.approx([16, 46], abs=1e-9)


def test_offset_equals_min_rect_of_round_join_for_rectangles() -> None:
    """pyclipper JT_ROUND offset = Minkowski sum with a disk. For a rectangle its
    minimum-area rectangle equals our miter offset (the DB unclip use case)."""
    r = rotated_rect(10, 20, 60, 12, 23)
    d = 5.0
    ang = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    disk = np.stack([np.cos(ang), np.sin(ang)], axis=1) * d
    round_join = (r[:, None, :] + disk[None, :, :]).reshape(-1, 2)
    _, a1, b1 = min_area_rect(round_join)
    _, a2, b2 = min_area_rect(offset_convex_polygon(r, d))
    assert sorted([a1, b1]) == pytest.approx(sorted([a2, b2]), rel=1e-4)


def test_unclip_distance_formula() -> None:
    r = rect_to_quad(0, 0, 100, 10)
    # D = A * ratio / L = 1000 * 1.5 / 220
    assert unclip_distance(r, 1.5) == pytest.approx(1000 * 1.5 / 220)


def test_iou_known_values() -> None:
    a = rect_to_quad(0, 0, 2, 2)
    assert polygon_iou(a, a) == pytest.approx(1.0)
    assert polygon_iou(a, rect_to_quad(1, 0, 3, 2)) == pytest.approx(1 / 3)
    assert polygon_iou(a, rect_to_quad(5, 5, 6, 6)) == 0.0
    # Diamond inscribed in the square: area 2 of 4 -> IoU 0.5
    diamond = np.array([[1, 0], [2, 1], [1, 2], [0, 1]], dtype=float)
    assert polygon_iou(a, diamond) == pytest.approx(0.5)
    assert intersection_over_smaller(a, diamond) == pytest.approx(1.0)


def test_clip_convex_inside_returns_subject() -> None:
    inner = rect_to_quad(1, 1, 2, 2)
    out = clip_convex(inner, rect_to_quad(0, 0, 3, 3))
    assert polygon_area(out) == pytest.approx(1.0)


@pytest.mark.parametrize("deg", [-40, -10, 0, 5, 30, 44, 135, 180, 200, 270])
def test_order_quad_starts_top_left_and_runs_clockwise(deg: float) -> None:
    r = rotated_rect(50, 50, 40, 10, deg)
    rng = np.random.default_rng(int(deg) + 360)
    q = order_quad(r[rng.permutation(4)])
    top = q[1] - q[0]
    assert abs(math.degrees(math.atan2(top[1], top[0]))) <= 45 + 1e-6  # top edge ~ rightward
    assert polygon_area(q, signed=True) > 0  # screen clockwise
