# Test các hư hỏng v2 (paper/halftone/watermark) + Degrader kinds v2.
import numpy as np
import pytest

from vnc.degrade import KINDS, OPS, ORDER, TRAIN_KINDS_V2, Degrader

NEW = ("paper", "halftone", "watermark")


@pytest.mark.parametrize("kind", NEW)
def test_new_ops_shape_range_dtype(kind):
    rng = np.random.default_rng(7)
    img = rng.random((97, 123)).astype(np.float32)
    out = OPS[kind](img.copy(), np.random.default_rng(7))
    assert out.shape == img.shape
    assert out.dtype == np.float32
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


@pytest.mark.parametrize("kind", NEW)
def test_new_ops_deterministic_and_change_image(kind):
    img = np.full((80, 80), 0.5, np.float32)
    a = OPS[kind](img.copy(), np.random.default_rng(11))
    b = OPS[kind](img.copy(), np.random.default_rng(11))
    c = OPS[kind](img.copy(), np.random.default_rng(12))
    np.testing.assert_array_equal(a, b)  # cùng seed → cùng kết quả
    assert float(np.abs(a - img).mean()) > 1e-4  # có tác dụng thật
    assert not np.array_equal(a, c)  # seed khác → kết quả khác


def test_kinds_registry_and_order():
    assert KINDS["v2"] == TRAIN_KINDS_V2
    for k in NEW:
        assert k in ORDER and k in OPS
    # v1 không đổi: không chứa kiểu mới (giữ tái lập các run cũ)
    assert not any(k in KINDS["v1"] for k in NEW)


def test_degrader_v2_runs_and_uses_new_kinds():
    deg = Degrader(kinds=TRAIN_KINDS_V2)
    rng = np.random.default_rng(0)
    img = rng.random((64, 64)).astype(np.float32)
    seen = set()
    for i in range(60):
        out, active = deg(img, np.random.default_rng(i))
        assert out.shape == img.shape and out.dtype == np.float32
        seen.update(active)
    assert seen & set(NEW), "60 lần chạy phải bật được ít nhất một kiểu mới"
