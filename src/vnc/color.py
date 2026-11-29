"""Chuyển đổi màu RGB <-> Lab và chuẩn hoá.

Quy ước (specs/decisions/0001):
    L_norm  = L / 50 - 1        -> [-1, 1]
    ab_norm = ab / 110          -> xấp xỉ [-1, 1]

Phía numpy (tiền xử lý, dataset) dùng skimage; phía torch (loss perceptual,
ghép ảnh đầu ra) dùng kornia để khả vi.
"""
from __future__ import annotations

import numpy as np
from skimage import color as skcolor

L_SCALE = 50.0
AB_SCALE = 110.0


# ----------------------------------------------------------------- numpy ---
def rgb_to_lab(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """uint8 HxWx3 RGB -> (L_norm 1xHxW, ab_norm 2xHxW), float32."""
    lab = skcolor.rgb2lab(rgb).astype(np.float32)
    L = lab[..., :1].transpose(2, 0, 1) / L_SCALE - 1.0
    ab = lab[..., 1:].transpose(2, 0, 1) / AB_SCALE
    return L, ab


def lab_to_rgb(L: np.ndarray, ab: np.ndarray) -> np.ndarray:
    """(L_norm 1xHxW, ab_norm 2xHxW) -> uint8 HxWx3 RGB (clip gamut)."""
    lab = np.concatenate([(L + 1.0) * L_SCALE, ab * AB_SCALE], axis=0).transpose(1, 2, 0)
    rgb = skcolor.lab2rgb(lab.astype(np.float64))
    return (np.clip(rgb, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def rgb_to_gray_L(rgb: np.ndarray) -> np.ndarray:
    """uint8 RGB -> L trong [0, 1] (HxW, float32). Dùng cho stage R / degradation."""
    lab = skcolor.rgb2lab(rgb)
    return (lab[..., 0] / 100.0).astype(np.float32)


def chroma_mean(rgb: np.ndarray) -> float:
    """Độ bão hoà trung bình (sqrt(a^2+b^2)) – để lọc ảnh vốn đã xám."""
    small = rgb[::4, ::4]
    lab = skcolor.rgb2lab(small)
    return float(np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2).mean())


def is_grayscale(rgb: np.ndarray, thresh: float = 3.0) -> bool:
    if rgb.ndim == 2 or rgb.shape[-1] == 1:
        return True
    return chroma_mean(rgb) < thresh


# ----------------------------------------------------------------- torch ---
def lab_norm_to_rgb_torch(L, ab):
    """Tensor B×1×H×W, B×2×H×W (chuẩn hoá) -> RGB B×3×H×W trong [0, 1], khả vi."""
    import kornia
    import torch

    lab = torch.cat([(L + 1.0) * L_SCALE, ab * AB_SCALE], dim=1)
    return kornia.color.lab_to_rgb(lab, clip=True)


def rgb_to_lab_norm_torch(rgb):
    """RGB B×3×H×W [0,1] -> (L_norm, ab_norm)."""
    import kornia

    lab = kornia.color.rgb_to_lab(rgb)
    return lab[:, :1] / L_SCALE - 1.0, lab[:, 1:] / AB_SCALE
