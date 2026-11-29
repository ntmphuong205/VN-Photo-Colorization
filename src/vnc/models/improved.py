"""Các thành phần cải tiến cho pix2pix (trục ablation A, specs/decisions/0001).

A1  ResNet34UNet          – encoder ResNet34 pretrained ImageNet + decoder U-Net (+ warm-up L1 ở train loop)
A2  PerceptualLoss        – đặc trưng VGG16-BN trên RGB, cấu hình theo DDColor
A3  colorfulness_loss     – 1 − CF (Hasler–Süsstrunk) trên RGB [0,1], theo DDColor
A4  add_spectral_norm     – spectral normalization cho discriminator
A5  SelfAttention         – khối SAGAN trong decoder ở độ phân giải 32×32 (tuỳ chọn)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ------------------------------------------------------------------ A5 ---
class SelfAttention(nn.Module):
    """Self-attention kiểu SAGAN (Zhang et al. 2019), gamma khởi tạo 0 -> ban đầu là identity."""

    def __init__(self, ch: int):
        super().__init__()
        self.q = nn.Conv2d(ch, ch // 8, 1)
        self.k = nn.Conv2d(ch, ch // 8, 1)
        self.v = nn.Conv2d(ch, ch, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b, c, h, w = x.shape
        q = self.q(x).flatten(2).transpose(1, 2)          # b, hw, c/8
        k = self.k(x).flatten(2)                          # b, c/8, hw
        attn = torch.softmax(q @ k / (k.shape[1] ** 0.5), dim=-1)
        v = self.v(x).flatten(2)                          # b, c, hw
        out = (v @ attn.transpose(1, 2)).view(b, c, h, w)
        return x + self.gamma * out


# ------------------------------------------------------------------ A1 ---
class UpBlock(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class ResNet34UNet(nn.Module):
    """G: L (1×H×W, [-1,1]) -> ab (2×H×W, tanh). Encoder ResNet34 (ImageNet), decoder U-Net.

    L được đưa về [0,1], nhân 3 kênh và chuẩn hoá theo ImageNet trước khi vào encoder.
    """

    def __init__(self, pretrained: bool = True, self_attention: bool = False, head: str = "reg",
                 anneal_T: float = 0.38):
        super().__init__()
        from torchvision.models import ResNet34_Weights, resnet34

        r = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)    # 64  @ H/2
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4  # 64@/4 128@/8 256@/16 512@/32
        self.d4 = UpBlock(512, 256, 256)                     # /16
        self.d3 = UpBlock(256, 128, 128)                     # /8  (32×32 với ảnh 256)
        self.attn = SelfAttention(128) if self_attention else nn.Identity()
        self.d2 = UpBlock(128, 64, 64)                       # /4
        self.d1 = UpBlock(64, 64, 64)                        # /2
        self.d0 = UpBlock(64, 1, 32)                         # /1, skip = L gốc
        self.head = nn.Sequential(nn.Conv2d(32, 2, 1), nn.Tanh())
        # head="cls" (decision 0012): phân loại ab vào Q bin ở 1/4 độ phân giải (lấy từ d2, 64@/4),
        # giải mã bằng annealed mean rồi upsample ×4. d1/d0/head vẫn giữ để nạp checkpoint A2 không lỗi.
        self.head_type, self.anneal_T = head, anneal_T
        if head == "cls":
            from ..abbins import Q, bin_centers

            self.cls_head = nn.Sequential(nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(True), nn.Conv2d(128, Q, 1))
            self.register_buffer("bins", bin_centers())
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def logits(self, L):
        """Chỉ cho head="cls": B×Q×H/4×W/4."""
        return self.cls_head(self._features(L, upto_d2=True))

    def decode(self, logits, size):
        from ..abbins import annealed_mean

        ab = annealed_mean(logits, self.bins, self.anneal_T)
        return F.interpolate(ab, size=size, mode="bilinear", align_corners=False)

    def forward(self, L):
        if self.head_type == "cls":
            return self.decode(self.logits(L), L.shape[-2:])
        return self.head(self._features(L))

    def _features(self, L, upto_d2: bool = False):
        x = ((L + 1) / 2).repeat(1, 3, 1, 1)
        x = (x - self.mean) / self.std
        s1 = self.stem(x)
        s2 = self.l1(self.pool(s1))
        s3 = self.l2(s2)
        s4 = self.l3(s3)
        b = self.l4(s4)
        y = self.d4(b, s4)
        y = self.attn(self.d3(y, s3))
        y = self.d2(y, s2)
        if upto_d2:
            return y
        y = self.d1(y, s1)
        return self.d0(y, L)


# ------------------------------------------------------------------ A2 ---
class PerceptualLoss(nn.Module):
    """L1 giữa đặc trưng VGG16-BN (conv1_1..conv5_1, trước ReLU) – cấu hình theo DDColor.

    Đầu vào RGB [0,1]; chuẩn hoá ImageNet bên trong. VGG đóng băng, luôn eval.
    """

    # chỉ số lớp conv1_1, conv2_1, conv3_1, conv4_1, conv5_1 trong vgg16_bn.features
    LAYERS = {0: 0.0625, 7: 0.125, 14: 0.25, 24: 0.5, 34: 1.0}

    def __init__(self):
        super().__init__()
        from torchvision.models import VGG16_BN_Weights, vgg16_bn

        feats = vgg16_bn(weights=VGG16_BN_Weights.IMAGENET1K_V1).features[: max(self.LAYERS) + 1]
        self.vgg = feats.eval()
        for p in self.vgg.parameters():
            p.requires_grad = False
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def train(self, mode: bool = True):  # VGG luôn ở eval (BN dùng running stats)
        super().train(mode)
        self.vgg.eval()
        return self

    def forward(self, pred_rgb, target_rgb):
        x = (pred_rgb - self.mean) / self.std
        y = (target_rgb - self.mean) / self.std
        loss = 0.0
        for i, layer in enumerate(self.vgg):
            x, y = layer(x), layer(y)
            if i in self.LAYERS:
                loss = loss + self.LAYERS[i] * F.l1_loss(x, y.detach())
        return loss


# ------------------------------------------------------------------ A3 ---
def colorfulness_loss(rgb: torch.Tensor) -> torch.Tensor:
    """1 − CF trung bình theo ảnh (DDColor ColorfulnessLoss, nhưng lấy mean thay vì sum theo batch).

    rgb: B×3×H×W trong [0,1].
    """
    R, G, B = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    rg = (R - G).abs().flatten(1)
    yb = (0.5 * (R + G) - B).abs().flatten(1)
    std_root = torch.sqrt(rg.std(1) ** 2 + yb.std(1) ** 2 + 1e-8)
    mean_root = torch.sqrt(rg.mean(1) ** 2 + yb.mean(1) ** 2 + 1e-8)
    return (1 - (std_root + 0.3 * mean_root)).mean()


# ------------------------------------------------------------------ A4 ---
def add_spectral_norm(net: nn.Module) -> nn.Module:
    for name, mod in net.named_children():
        if isinstance(mod, nn.Conv2d):
            setattr(net, name, nn.utils.spectral_norm(mod))
        else:
            add_spectral_norm(mod)
    return net
