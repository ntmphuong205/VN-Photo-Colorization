"""Stage R – Phục hồi kênh sáng L (L hỏng → L sạch), theo specs/decisions/0001.

Kiến trúc: NAFNet nhẹ (Chen et al., ECCV 2022 – Simple Baselines for Image Restoration),
học phần dư `L_hat = clamp(L_deg + delta, -1, 1)`, không BatchNorm (dùng LayerNorm2d để ổn định
khi mức độ hư hỏng thay đổi), tự đệm phản chiếu bội số 16 nên nhận mọi kích thước/tỉ lệ ảnh.

Loss (không GAN theo 0001 để không bịa chi tiết lịch sử):
    Charbonnier L1 + Multi-scale Sobel Edge L1 + VGG16-BN Perceptual (trên L lặp 3 kênh).
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=1, keepdim=True)
        var = (x - mu).pow(2).mean(dim=1, keepdim=True)
        return (x - mu) / torch.sqrt(var + self.eps) * self.weight + self.bias


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    """Khối NAFNet chuẩn: LayerNorm2d → DWConv → SimpleGate → SCA + FFN, beta/gamma khởi tạo 0."""

    def __init__(self, c: int, dw_expand: int = 2, ffn_expand: int = 2):
        super().__init__()
        dw_ch = c * dw_expand
        self.norm1 = LayerNorm2d(c)
        self.conv1 = nn.Conv2d(c, dw_ch, 1)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, 3, padding=1, groups=dw_ch)
        self.sg = SimpleGate()
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dw_ch // 2, dw_ch // 2, 1))
        self.conv3 = nn.Conv2d(dw_ch // 2, c, 1)

        ffn_ch = c * ffn_expand
        self.norm2 = LayerNorm2d(c)
        self.conv4 = nn.Conv2d(c, ffn_ch, 1)
        self.conv5 = nn.Conv2d(ffn_ch // 2, c, 1)

        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.norm1(inp)
        x = self.sg(self.conv2(self.conv1(x)))
        x = self.conv3(x * self.sca(x))
        y = inp + x * self.beta
        x = self.conv5(self.sg(self.conv4(self.norm2(y))))
        return y + x * self.gamma


class NAFNetRestorer(nn.Module):
    """Stage R: L_deg (B×1×H×W, [-1, 1]) → L_clean (B×1×H×W, [-1, 1])."""

    def __init__(
        self,
        width: int = 32,
        enc_blks: tuple[int, ...] = (1, 1, 1, 4),
        mid_blks: int = 2,
        dec_blks: tuple[int, ...] = (1, 1, 1, 1),
    ):
        super().__init__()
        self.intro = nn.Conv2d(1, width, 3, padding=1)
        self.ending = nn.Conv2d(width, 1, 3, padding=1)
        nn.init.zeros_(self.ending.weight)
        nn.init.zeros_(self.ending.bias)

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()

        ch = width
        for n in enc_blks:
            self.encoders.append(nn.Sequential(*[NAFBlock(ch) for _ in range(n)]))
            self.downs.append(nn.Conv2d(ch, ch * 2, 2, stride=2))
            ch *= 2

        self.middle = nn.Sequential(*[NAFBlock(ch) for _ in range(mid_blks)])

        for n in dec_blks:
            self.ups.append(nn.Sequential(nn.Conv2d(ch, ch * 2, 1, bias=False), nn.PixelShuffle(2)))
            ch //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(ch) for _ in range(n)]))

        self.padder_size = 2 ** len(enc_blks)

    def _pad(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        _, _, h, w = x.shape
        ph = (self.padder_size - h % self.padder_size) % self.padder_size
        pw = (self.padder_size - w % self.padder_size) % self.padder_size
        if ph or pw:
            mode = "reflect" if (h > ph and w > pw) else "replicate"
            x = F.pad(x, (0, pw, 0, ph), mode=mode)
        return x, h, w

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x, h, w = self._pad(inp)
        f = self.intro(x)
        skips = []
        for enc, down in zip(self.encoders, self.downs):
            f = enc(f)
            skips.append(f)
            f = down(f)
        f = self.middle(f)
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips)):
            f = dec(up(f) + skip)
        delta = self.ending(f)[..., :h, :w]
        return (inp + delta).clamp(-1.0, 1.0)


def build_restorer(cfg: dict) -> nn.Module:
    return NAFNetRestorer(
        width=int(cfg.get("width", 32)),
        enc_blks=tuple(cfg.get("enc_blks", (1, 1, 1, 4))),
        mid_blks=int(cfg.get("mid_blks", 2)),
        dec_blks=tuple(cfg.get("dec_blks", (1, 1, 1, 1))),
    )


def load_restorer(ckpt: str | Path, device="cpu") -> tuple[nn.Module, dict]:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    R = build_restorer(cfg["model"]).to(device)
    R.load_state_dict(ck["R"])
    R.eval()
    return R, cfg


def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    # Tính ở float32 để tránh eps^2 = 1e-6 tràn dưới thành 0 khi dùng AMP fp16 (gây NaN gradient)
    diff = pred.float() - target.float()
    return torch.sqrt(diff * diff + eps * eps).mean()


class MultiScaleSobelLoss(nn.Module):
    """L1 trên độ dốc Sobel (2 tỉ lệ) giúp giữ nét chi tiết, tránh ảnh phục hồi bị mờ bệt."""

    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3) / 4.0
        ky = kx.transpose(2, 3).contiguous()
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)

    def _grad(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return F.conv2d(x, self.kx, padding=1), F.conv2d(x, self.ky, padding=1)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = 0.0
        for scale in (1, 2):
            p = pred if scale == 1 else F.avg_pool2d(pred, 2)
            t = target if scale == 1 else F.avg_pool2d(target, 2)
            gpx, gpy = self._grad(p)
            gtx, gty = self._grad(t)
            loss = loss + (F.l1_loss(gpx, gtx) + F.l1_loss(gpy, gty)) * (0.5 if scale == 2 else 1.0)
        return loss
