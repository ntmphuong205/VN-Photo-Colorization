"""Gợi ý màu (user hints) kiểu Zhang et al. 2017 "Real-Time User-Guided Image Colorization" – decision 0014.

Một gợi ý = ô vuông cạnh `s` px tại (y, x) mang màu ab trung bình của ảnh thật trong ô đó.
Biểu diễn đưa vào G: tensor 3×H×W = [a, b, mask] (ab chuẩn hoá /110; 0 ngoài ô gợi ý; mask = 1 trong ô).

- `sample_points`: rút điểm gợi ý từ ab thật (train: ngẫu nhiên; benchmark: cố định theo seed).
  mode="uniform" – vị trí đều trên ảnh; mode="green" – vị trí trong vùng GT xanh lá (mô phỏng người dùng
  chấm vào quân phục; rơi về uniform nếu ảnh không có xanh lá).
- `rasterize`: vẽ danh sách điểm ra tensor 3×H×W ở độ phân giải bất kỳ (toạ độ theo tỉ lệ 0–1).
- `sample_k_train`: số gợi ý lúc train: 0 với xác suất p0, còn lại ~ Geometric(p), tối đa k_max.
"""
from __future__ import annotations

import numpy as np

from .color import AB_SCALE


def sample_k_train(rng: np.random.Generator, p0: float = 0.5, p: float = 0.125, k_max: int = 32,
                   sparse_p: float = 0.0) -> int:
    if rng.random() < p0:
        return 0
    # sparse_p > 0 (H3b): tăng tỉ lệ batch chỉ có 1–3 gợi ý (sát hành vi người dùng thật chấm 1–3 điểm)
    if sparse_p > 0 and rng.random() < sparse_p:
        return int(rng.integers(1, 4))
    return int(min(rng.geometric(p), k_max))


def _green_mask(ab: np.ndarray) -> np.ndarray:
    a, b = ab[0] * AB_SCALE, ab[1] * AB_SCALE
    h = np.degrees(np.arctan2(b, a)) % 360
    return (np.hypot(a, b) > 12) & (h >= 105) & (h <= 170)


def sample_points(ab: np.ndarray, k: int, rng: np.random.Generator, size_range=(3, 9),
                  mode: str = "uniform") -> list[tuple[float, float, float, float, float]]:
    """ab: 2×H×W (chuẩn hoá). Trả về [(y01, x01, s01, a, b)] – toạ độ/kích thước theo tỉ lệ cạnh ngắn.

    mode:
      - "uniform": vị trí đều trên ảnh
      - "green": trong vùng GT xanh lá (mô phỏng chấm vào quân phục)
      - "chroma": pha 50% đều + 50% ưu tiên vùng có sắc độ rõ (cho train H3 học chấm đúng vật thể)
    """
    _, H, W = ab.shape
    if k <= 0:
        return []
    cand = None
    chroma_cand = None
    if mode == "green":
        ys, xs = np.nonzero(_green_mask(ab))
        if len(ys):
            cand = (ys, xs)
    elif mode == "chroma":
        c = np.hypot(ab[0] * AB_SCALE, ab[1] * AB_SCALE)
        ys, xs = np.nonzero(c > 12.0)
        if len(ys):
            chroma_cand = (ys, xs)
    pts = []
    short = min(H, W)
    for _ in range(k):
        s = int(rng.integers(size_range[0], size_range[1] + 1))
        if cand is not None:
            i = int(rng.integers(0, len(cand[0])))
            y, x = int(cand[0][i]), int(cand[1][i])
        elif chroma_cand is not None and rng.random() < 0.5:
            i = int(rng.integers(0, len(chroma_cand[0])))
            y, x = int(chroma_cand[0][i]), int(chroma_cand[1][i])
        else:
            y, x = int(rng.integers(0, H)), int(rng.integers(0, W))
        y0, y1 = max(0, y - s // 2), min(H, y - s // 2 + s)
        x0, x1 = max(0, x - s // 2), min(W, x - s // 2 + s)
        a, b = ab[:, y0:y1, x0:x1].reshape(2, -1).mean(1)
        pts.append(((y + 0.5) / H, (x + 0.5) / W, s / short, float(a), float(b)))
    return pts


def rasterize(points, H: int, W: int) -> np.ndarray:
    out = np.zeros((3, H, W), np.float32)
    short = min(H, W)
    for y01, x01, s01, a, b in points:
        s = max(1, round(s01 * short))
        y, x = int(y01 * H), int(x01 * W)
        y0, y1 = max(0, y - s // 2), min(H, y - s // 2 + s)
        x0, x1 = max(0, x - s // 2), min(W, x - s // 2 + s)
        out[0, y0:y1, x0:x1] = a
        out[1, y0:y1, x0:x1] = b
        out[2, y0:y1, x0:x1] = 1.0
    return out
