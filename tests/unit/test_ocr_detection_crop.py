"""DB post-processing, coordinate restoration, cropping and OCR post-processing."""

import math

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from document_intelligence.ocr.crop import (  # noqa: E402
    apply_homography,
    crop_quad,
    homography_from_quad,
)
from document_intelligence.ocr.detection import DBParams, DBStats, db_postprocess  # noqa: E402
from document_intelligence.ocr.geometry import polygon_iou, unclip_distance  # noqa: E402
from document_intelligence.ocr.postprocess import (  # noqa: E402
    OCRLine,
    normalize_text,
    sort_reading_order,
    suppress_duplicates,
)
from document_intelligence.ocr.preprocess import ImageTransform  # noqa: E402


def _rot(cx: float, cy: float, w: float, h: float, deg: float) -> "np.ndarray":
    t = math.radians(deg)
    u = np.array([math.cos(t), math.sin(t)])
    v = np.array([-math.sin(t), math.cos(t)])
    c = np.array([cx, cy])
    return np.array([c - u * w / 2 - v * h / 2, c + u * w / 2 - v * h / 2,
                     c + u * w / 2 + v * h / 2, c - u * w / 2 + v * h / 2])


def _prob_map(h: int, w: int, kernels: list["np.ndarray"], p: float = 0.95) -> "np.ndarray":
    m = np.zeros((h, w), np.float32)
    for k in kernels:
        cv2.fillPoly(m, [np.round(k).astype(np.int32).reshape(-1, 1, 2)], p)
    return m


def test_db_recovers_kernels_and_restores_original_coordinates() -> None:
    # Model input 640x480 from an original 1280x960 page (scale 0.5) -> boxes must come back
    # in original pixels, expanded by the unclip offset.
    kernels = [_rot(200, 100, 200, 16, 0), _rot(400, 300, 260, 20, 12)]
    prob = _prob_map(480, 640, kernels)
    tf = ImageTransform(src_w=1280, src_h=960, dst_w=640, dst_h=480, scale_x=0.5, scale_y=0.5)
    st = DBStats()
    boxes = db_postprocess(prob, tf, DBParams(), stats=st)
    assert st.kept == 2 and len(boxes) == 2
    for k in kernels:
        d = unclip_distance(k, 1.5)
        exp_model = _rot(*k.mean(axis=0), np.linalg.norm(k[1] - k[0]) + 2 * d,
                         np.linalg.norm(k[3] - k[0]) + 2 * d,
                         math.degrees(math.atan2(*(k[1] - k[0])[::-1])))
        expected = tf.to_original(exp_model)
        best = max(boxes, key=lambda b, e=expected: polygon_iou(b.quad, e))
        if abs(k[0][1] - k[1][1]) < 1e-9:
            # axis-aligned kernel: rasterisation is exact -> coordinates match to 1e-6 px
            assert np.allclose(best.quad, expected, atol=1e-6)
        else:
            # rotated kernel: the jagged raster edge makes the fitted rectangle ~1 px
            # taller (measured 21.4 vs 20 px), so only near-identity is required
            assert polygon_iou(best.quad, expected) > 0.9
    for b in boxes:
        assert 0.85 < b.score <= 0.95  # rect rasterised with int truncation includes edge 0s
        assert b.quad[:, 0].max() <= 1280 and b.quad[:, 1].max() <= 960


def test_db_filters_by_box_threshold_and_size() -> None:
    prob = _prob_map(200, 200, [_rot(50, 50, 60, 10, 0)], p=0.4)  # above thresh, low score
    prob += _prob_map(200, 200, [_rot(150, 150, 2, 2, 0)], p=0.99)  # too small
    st = DBStats()
    out = db_postprocess(prob, ImageTransform(200, 200, 200, 200, 1, 1), DBParams(), stats=st)
    assert out == []
    assert st.dropped_score == 1 and st.dropped_small == 1


def test_homography_matches_opencv() -> None:
    src = np.array([[10, 20], [210, 35], [205, 85], [5, 70]], dtype=np.float64)
    dst = np.array([[0, 0], [200, 0], [200, 50], [0, 50]], dtype=np.float64)
    m = homography_from_quad(src, dst)
    ref = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    assert np.allclose(m, ref, atol=1e-6)
    assert np.allclose(apply_homography(m, src), dst, atol=1e-9)


def test_crop_rectifies_rotated_text_and_maps_back() -> None:
    img = np.full((400, 600, 3), 255, np.uint8)
    quad = _rot(300, 200, 300, 40, 20)
    cv2.fillPoly(img, [np.round(quad).astype(np.int32).reshape(-1, 1, 2)], (0, 0, 0))
    c = crop_quad(img, quad)
    assert not c.rotated90
    assert abs(c.image.shape[1] - 300) <= 1 and abs(c.image.shape[0] - 40) <= 1
    assert c.image[5:-5, 5:-5].mean() < 10  # interior is the dark text area
    corners = np.array([[0, 0], [c.width, 0], [c.width, c.height], [0, c.height]], float)
    assert np.allclose(c.crop_to_page(corners), quad, atol=1e-6)


def test_tall_crop_is_rotated_and_maps_back() -> None:
    img = np.zeros((300, 300, 3), np.uint8)
    quad = np.array([[100, 20], [130, 20], [130, 220], [100, 220]], float)
    c = crop_quad(img, quad)
    assert c.rotated90 and c.image.shape[:2] == (30, 200)
    # crop pixel (x'=0, y'=0) after CCW rotation is rectified (W-1, 0) -> page (129, 20)
    assert np.allclose(c.crop_to_page([[0, 0]])[0], [129, 20], atol=1e-6)


def _line(x0: float, y0: float, x1: float, y1: float, text: str, s: float = 0.9) -> OCRLine:
    q = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    return OCRLine(quad=q, text_raw=text, text=text, det_score=s, rec_score=s)


def test_reading_order_rows_are_scale_invariant() -> None:
    for scale in (1.0, 3.0):
        lines = [_line(300, 102, 500, 122, "C"), _line(10, 100, 200, 120, "A"),
                 _line(10, 140, 200, 160, "D"), _line(220, 98, 290, 121, "B")]
        for ln in lines:
            ln.quad *= scale
        assert [ln.text for ln in sort_reading_order(lines)] == ["A", "B", "C", "D"]


def test_duplicate_suppression() -> None:
    a = _line(0, 0, 100, 20, "hello world", 0.9)
    b = _line(1, 1, 101, 21, "hello world", 0.8)  # same box
    c = _line(10, 2, 50, 18, "hello", 0.95)  # contained substring
    d = _line(0, 40, 100, 60, "other", 0.9)
    kept, dropped = suppress_duplicates([a, b, c, d])
    assert {ln.text for ln in kept} == {"hello world", "other"} or \
        {ln.text for ln in kept} == {"hello", "other"}
    assert len(dropped) == 2 and all("dropped_duplicate" in x.flags for x in dropped)


def test_normalize_text_composes_hangul_jamo() -> None:
    assert normalize_text("한글  OCR ") == "한글 OCR"
    assert normalize_text("①２", form="NFKC") == "12"
    assert normalize_text("①２") == "①２"  # NFC keeps compatibility characters
