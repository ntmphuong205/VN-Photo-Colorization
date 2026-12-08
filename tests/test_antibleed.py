# Test hậu xử lý chống lem (vnc.antibleed).
import numpy as np

from vnc.antibleed import smooth_ab, smooth_rgb


def _two_band_image():
    """Hai dải sáng/tối tách bởi biên dọc; màu lem qua biên + một đốm nhỏ."""
    H = W = 120
    L = np.full((H, W), 0.25, np.float32)
    L[:, 60:] = 0.75
    ab = np.zeros((H, W, 2), np.float32)
    ab[:, :60, 0] = 30.0   # nửa trái: a=30
    ab[:, 60:, 1] = 30.0   # nửa phải: b=30
    ab[:, 55:65, 0] = 15.0  # dải lem quanh biên
    ab[20:26, 20:26] = (-40.0, 40.0)  # đốm lạc màu trong vùng trái
    return L, ab


def test_shapes_and_strength_zero_is_identity():
    L, ab = _two_band_image()
    out = smooth_ab(L, ab)
    assert out.shape == ab.shape and out.dtype == np.float32
    np.testing.assert_array_equal(smooth_ab(L, ab, strength=0.0), ab)


def test_deterministic():
    L, ab = _two_band_image()
    np.testing.assert_array_equal(smooth_ab(L, ab), smooth_ab(L, ab))


def test_reduces_speckle_and_keeps_region_colors():
    L, ab = _two_band_image()
    out = smooth_ab(L, ab, strength=0.65)
    # đốm lạc màu bị kéo về màu vùng
    blob_err_in = np.abs(ab[20:26, 20:26, 0] - 30.0).mean()
    blob_err_out = np.abs(out[20:26, 20:26, 0] - 30.0).mean()
    assert blob_err_out < 0.5 * blob_err_in
    # lõi hai vùng vẫn giữ màu của mình
    assert abs(float(out[:, :40, 0].mean()) - 30.0) < 6.0
    assert abs(float(out[:, 80:, 1].mean()) - 30.0) < 6.0


def test_smooth_rgb_roundtrip():
    rng = np.random.default_rng(0)
    rgb = (rng.random((80, 100, 3)) * 255).astype(np.uint8)
    out = smooth_rgb(rgb)
    assert out.shape == rgb.shape and out.dtype == np.uint8
