"""Preprocessing and coordinate-transform correctness (original <-> model input)."""

import pytest

np = pytest.importorskip("numpy")

from document_intelligence.ocr.preprocess import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    ImageTransform,
    RecResizeSpec,
    denormalize_chw,
    det_target_size,
    ensure_bgr_u8,
    normalize_to_chw,
    rec_batch_width,
)


@pytest.mark.parametrize(("h", "w", "lim", "typ", "expect"), [
    (2339, 1653, 64, "min", (2336, 1664)),  # 200 dpi A4: no scaling, rounded to /32
    (40, 300, 64, "min", (64, 480)),  # short side enlarged to 64
    (2339, 1653, 960, "max", (960, 672)),  # long side capped at 960
    (500, 400, 960, "max", (512, 384)),  # /32 rounding; round(12.5) == 12 (banker's)
    (1000, 500, 960, "resize_long", (960, 480)),
    (10, 10, 64, "min", (64, 64)),
    (5000, 1000, 64, "min", (4000, 800)),  # max_side_limit 4000
])
def test_det_target_size(h: int, w: int, lim: int, typ: str, expect: tuple[int, int]) -> None:
    assert det_target_size(h, w, limit_side_len=lim, limit_type=typ) == expect  # type: ignore[arg-type]


def test_transform_roundtrip_is_identity() -> None:
    tf = ImageTransform(src_w=1653, src_h=2339, dst_w=672, dst_h=960, scale_x=672 / 1653,
                        scale_y=960 / 2339)
    rng = np.random.default_rng(0)
    pts = rng.uniform([0, 0], [1653, 2339], size=(100, 2))
    back = tf.to_original(tf.to_model(pts))
    assert np.abs(back - pts).max() < 1e-9


def test_transform_matches_pixel_content_after_resize() -> None:
    """Draw a box, resize like the detector does, find the box in the resized image and map
    it back: the recovered coordinates must agree with the original within ~1 source px."""
    cv2 = pytest.importorskip("cv2")
    from document_intelligence.ocr.preprocess import resize_for_detection

    img = np.zeros((1170, 827, 3), np.uint8)  # odd size -> anisotropic scale after /32
    x0, y0, x1, y1 = 101, 333, 702, 380
    img[y0:y1, x0:x1] = 255
    resized, tf = resize_for_detection(img, limit_side_len=480, limit_type="max")
    assert tf.scale_x != tf.scale_y
    ys, xs = np.nonzero(resized[:, :, 0] > 127)
    model_box = np.array([[xs.min(), ys.min()], [xs.max() + 1, ys.max() + 1]], float)
    orig = tf.to_original(model_box)
    assert np.allclose(orig, [[x0, y0], [x1, y1]], atol=1 / min(tf.scale_x, tf.scale_y) + 0.5)
    del cv2


def test_map_size_to_original_for_strided_maps() -> None:
    tf = ImageTransform(800, 600, 640, 480, 0.8, 0.8)
    stride4 = tf.map_size_to_original(160, 120)
    assert stride4.to_original([[160, 120]])[0] == pytest.approx([800, 600])


def test_normalize_matches_formula_and_inverts() -> None:
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(7, 9, 3), dtype=np.uint8)
    chw = normalize_to_chw(img)
    ref = ((img.astype(np.float64) / 255 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)
    assert chw.dtype == np.float32 and chw.shape == (3, 7, 9)
    assert np.abs(chw - ref).max() < 1e-5
    assert np.array_equal(denormalize_chw(chw), img)


def test_ensure_bgr_from_rgb_and_gray() -> None:
    rgb = np.zeros((2, 2, 3), np.uint8)
    rgb[..., 0] = 200  # red
    bgr = ensure_bgr_u8(rgb, input_order="RGB")
    assert bgr[0, 0].tolist() == [0, 0, 200]
    g = ensure_bgr_u8(np.full((3, 4), 7, np.uint8))
    assert g.shape == (3, 4, 3) and int(g.max()) == 7
    with pytest.raises(TypeError):
        ensure_bgr_u8(np.zeros((2, 2, 3), np.float32))


def test_rec_resize_and_padding() -> None:
    pytest.importorskip("cv2")
    from document_intelligence.ocr.preprocess import resize_norm_rec

    spec = RecResizeSpec()
    short = np.full((24, 40, 3), 255, np.uint8)  # ratio 1.67 < 320/48
    long_ = np.full((30, 600, 3), 0, np.uint8)  # ratio 20
    bw = rec_batch_width([short, long_], spec)
    assert bw == 48 * 20
    out, valid, tf = resize_norm_rec(short, bw, spec)
    assert out.shape == (3, 48, bw) and valid == 80  # ceil(48 * 40/24)
    assert np.allclose(out[:, :, :valid], 1.0) and np.allclose(out[:, :, valid:], 0.0)
    assert tf.to_original([[valid, 48]])[0] == pytest.approx([40, 24])
    assert rec_batch_width([np.zeros((10, 10000, 3), np.uint8)], spec) == spec.max_width
