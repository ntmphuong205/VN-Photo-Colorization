"""Lượng tử hoá ab thành lưới bin + cân bằng lại màu hiếm (Zhang et al., ECCV 2016) – decision 0012.

Lưới cố định: tâm bin a, b ∈ {-110, -100, …, 110} (bước 10) → 23×23 = 529 bin, ở đơn vị chuẩn hoá ab/110.
Bin ngoài gamut không bao giờ là đích nên chỉ tốn một ít tham số của head.

- `nearest_bin`: chỉ số bin gần nhất của mỗi pixel (O(1) bằng làm tròn).
- `soft_encode`: phân phối đích mềm (Gauss σ=5 trên khoảng cách ab) cho cross-entropy.
- `estimate_prior` + `rebalance_weights`: trọng số w ∝ 1/((1−λ)p̃ + λ/Q), chuẩn hoá E_p[w]=1.
- `annealed_mean`: giải mã logits → ab bằng kỳ vọng softmax(logits/T), khả vi (perceptual/GAN đi qua được).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .color import AB_SCALE

STEP = 10.0
N_SIDE = 23
Q = N_SIDE * N_SIDE


def bin_centers() -> torch.Tensor:
    """Q×2, đơn vị chuẩn hoá (ab/110). Hàng thứ i*23+j ứng với (a_i, b_j)."""
    c = torch.arange(N_SIDE, dtype=torch.float32) * STEP - 110.0
    a, b = torch.meshgrid(c, c, indexing="ij")
    return torch.stack([a.reshape(-1), b.reshape(-1)], 1) / AB_SCALE


def nearest_bin(ab: torch.Tensor) -> torch.Tensor:
    """ab: B×2×H×W chuẩn hoá -> B×H×W chỉ số bin (long)."""
    idx = ((ab * AB_SCALE + 110.0) / STEP).round().clamp(0, N_SIDE - 1).long()
    return idx[:, 0] * N_SIDE + idx[:, 1]


def soft_encode(ab: torch.Tensor, centers: torch.Tensor, sigma: float = 5.0) -> torch.Tensor:
    """ab: B×2×h×w -> B×Q×h×w phân phối mềm (tổng = 1 theo kênh)."""
    B, _, h, w = ab.shape
    x = ab.permute(0, 2, 3, 1).reshape(-1, 2) * AB_SCALE
    d2 = torch.cdist(x, centers * AB_SCALE).pow(2)
    p = torch.softmax(-d2 / (2 * sigma ** 2), dim=1)
    return p.reshape(B, h, w, -1).permute(0, 3, 1, 2)


def annealed_mean(logits: torch.Tensor, centers: torch.Tensor, T: float = 0.38) -> torch.Tensor:
    """logits B×Q×h×w -> ab B×2×h×w (chuẩn hoá)."""
    p = torch.softmax(logits / T, dim=1)
    return torch.einsum("bqhw,qc->bchw", p, centers)


@torch.no_grad()
def estimate_prior(loader, n_batches: int, pool: int = 4) -> np.ndarray:
    """Tần suất bin trên dữ liệu train (ab đã avg-pool `pool` như khi tính loss), làm mượt Gauss σ=5."""
    hist = torch.zeros(Q, dtype=torch.float64)
    for i, b in enumerate(loader):
        if i >= n_batches:
            break
        ab = F.avg_pool2d(b["ab"], pool) if pool > 1 else b["ab"]
        hist += torch.bincount(nearest_bin(ab).reshape(-1), minlength=Q).double()
    p = (hist / hist.sum()).reshape(1, 1, N_SIDE, N_SIDE).float()
    k = torch.arange(-2, 3, dtype=torch.float32)
    g = torch.exp(-(k ** 2) / (2 * 0.5 ** 2))  # σ = 5 đơn vị ab = 0,5 bin
    g = g / g.sum()
    p = F.conv2d(p, g.view(1, 1, 1, 5), padding=(0, 2))
    p = F.conv2d(p, g.view(1, 1, 5, 1), padding=(2, 0))
    p = p.reshape(-1)
    return (p / p.sum()).numpy()


def rebalance_weights(prior: np.ndarray, lam: float = 0.5) -> np.ndarray:
    w = 1.0 / ((1 - lam) * prior + lam / len(prior))
    return (w / (prior * w).sum()).astype(np.float32)
