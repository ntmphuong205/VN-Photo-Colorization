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
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

_CLIP_CACHE: dict[tuple[str, str], nn.Module] = {}


class _StubCLIPVision(nn.Module):
    """Bộ trích đặc trưng giả nhẹ (0 tải mạng) dùng riêng cho unit test / smoke test offline."""

    def __init__(self, dim: int = 768):
        super().__init__()
        g = torch.Generator().manual_seed(2026)
        self.proj = nn.Conv2d(3, dim, kernel_size=16, stride=16, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.randn(self.proj.weight.shape, generator=g) * 0.05)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        p = self.proj(x).flatten(2).transpose(1, 2)  # B × 196 × dim
        cls = p.mean(dim=1, keepdim=True)
        return torch.cat([cls, p], dim=1)            # B × 197 × dim


def _get_frozen_clip(variant: str, device: torch.device) -> nn.Module:
    """Nạp & cache encoder thị giác CLIP đóng băng (không lưu vào checkpoint G để giữ .pt ~105 MB)."""
    key = (variant, str(device))
    if key not in _CLIP_CACHE:
        if variant == "stub":
            net: nn.Module = _StubCLIPVision(768)
        elif variant == "clip_b16":
            import timm

            net = timm.create_model("vit_base_patch16_clip_224.openai", pretrained=True, num_classes=0)
        else:
            raise ValueError(f"clip_ctx không hỗ trợ: {variant}")
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        _CLIP_CACHE[key] = net.to(device)
    return _CLIP_CACHE[key]


class CLIPContextFusion(nn.Module):
    """Trộn ngữ cảnh toàn cục (CLS) + không gian (14×14 patch) của CLIP ViT-B/16 vào đặc trưng U-Net bằng FiLM.

    Lớp cuối khởi tạo 0 tuyệt đối → ở bước 0 trả về `feat` nguyên bản (warm-start 100% từ v3oliu2x không sốc GAN).
    """

    def __init__(self, ch: int, ctx_dim: int = 768, mid: int = 128):
        super().__init__()
        self.global_film = nn.Sequential(
            nn.Linear(ctx_dim, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, ch * 2),
        )
        self.spatial_film = nn.Sequential(
            nn.Conv2d(ctx_dim, mid, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, mid, 3, padding=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, ch * 2, 1),
        )
        nn.init.zeros_(self.global_film[-1].weight)
        nn.init.zeros_(self.global_film[-1].bias)
        nn.init.zeros_(self.spatial_film[-1].weight)
        nn.init.zeros_(self.spatial_film[-1].bias)

    def forward(self, feat: torch.Tensor, cls_tok: torch.Tensor, patch_map: torch.Tensor) -> torch.Tensor:
        gg, bg = self.global_film(cls_tok).chunk(2, dim=1)
        gg, bg = gg[:, :, None, None], bg[:, :, None, None]
        pm = F.interpolate(patch_map, size=feat.shape[-2:], mode="bilinear", align_corners=False)
        gs, bs = self.spatial_film(pm).chunk(2, dim=1)
        return feat * (1.0 + gg + gs) + (bg + bs)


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


class HintCrossAttnFiLM(nn.Module):
    """Lan màu ngữ nghĩa từ các điểm gợi ý (k >= 1) ra toàn vùng cùng vật thể bằng Cross-Attention + Null token + FiLM.

    - Chỉ tính attention O(N × K) từ mọi pixel sang các ô có gợi ý (K thường 1..32), rất nhẹ ở mọi độ phân giải.
    - Có `null_logit` học được: pixel khác vật thể (da mặt, nền trời) dồn trọng số vào null → không bị loang màu.
    - Khi ảnh không có gợi ý (`mask.sum() == 0`): cổng `has_any = 0` → trả về `feat` NGUYÊN BẢN (0 sai khác tuyệt đối).
    - `spatial_gate=True` (H3b): cổng hoá theo bản đồ tin cậy không gian `gate = has_any * prop_conf` → vùng chưa
      được chấm (`conf ≈ 0` như da mặt, cờ đỏ) giữ nguyên 100% đặc trưng tự động, không bị kéo về xám nhạt.
    """

    def __init__(self, ch: int, dim: int = 64, spatial_gate: bool = False):
        super().__init__()
        self.spatial_gate = spatial_gate
        self.q_proj = nn.Conv2d(ch, dim, 1, bias=False)
        self.k_proj = nn.Conv2d(ch, dim, 1, bias=False)
        # Khởi tạo k_proj = q_proj để ngay từ bước 0, hai pixel cùng đặc trưng ResNet34 có cos(q, k) ≈ +1 (> null_logit)
        with torch.no_grad():
            self.k_proj.weight.copy_(self.q_proj.weight)
        self.scale = nn.Parameter(torch.tensor(8.0))
        self.dist_decay = nn.Parameter(torch.tensor(1.0 if spatial_gate else 0.5))
        self.null_logit = nn.Parameter(torch.tensor(3.5 if spatial_gate else 2.0))
        self.film = nn.Sequential(
            nn.Conv2d(3, ch, 3, padding=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch, ch * 2, 3, padding=1, bias=False),
        )
        nn.init.zeros_(self.film[-1].weight)

    def forward(self, feat: torch.Tensor, hint: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, _, h, w = feat.shape
        n = h * w
        hp = _pool_hint(hint, feat)  # B×3×H×W: [a, b, has]
        h_ab, h_m = hp[:, :2], hp[:, 2]

        q = F.normalize(self.q_proj(feat), dim=1)  # B×d×H×W
        k = F.normalize(self.k_proj(feat), dim=1)

        yy = torch.linspace(-1.0, 1.0, h, device=feat.device, dtype=feat.dtype)
        xx = torch.linspace(-1.0, 1.0, w, device=feat.device, dtype=feat.dtype)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        coords = torch.stack([gy.flatten(), gx.flatten()], dim=1)  # N×2

        prop_ab = feat.new_zeros(b, 2, h, w)
        prop_conf = feat.new_zeros(b, 1, h, w)
        has_any = feat.new_zeros(b, 1, 1, 1)
        scale = self.scale.clamp(1.0, 25.0)
        decay = self.dist_decay.clamp(0.0, 10.0)

        for bi in range(b):
            idx = torch.nonzero(h_m[bi].flatten() > 0.5, as_tuple=False).squeeze(1)
            if idx.numel() == 0:
                continue
            has_any[bi] = 1.0
            qi = q[bi].flatten(1).transpose(0, 1)         # N×d
            kj = k[bi].flatten(1)[:, idx]                 # d×K
            sim = (qi @ kj) * scale                       # N×K
            dist = torch.cdist(coords, coords[idx])       # N×K
            logits = sim - decay * dist
            null_col = self.null_logit.expand(n, 1)
            w_all = F.softmax(torch.cat([logits, null_col], dim=1), dim=1)
            w_h = w_all[:, :-1]                           # N×K
            conf = 1.0 - w_all[:, -1]                     # N
            v_ab = h_ab[bi].flatten(1)[:, idx].transpose(0, 1)  # K×2
            prop_ab[bi] = (w_h @ v_ab).transpose(0, 1).view(2, h, w)
            prop_conf[bi, 0] = conf.view(h, w)

        prop = torch.cat([prop_ab, prop_conf], dim=1)     # B×3×H×W
        gamma, beta = self.film(prop).chunk(2, dim=1)
        gate = (has_any * prop_conf) if self.spatial_gate else has_any
        out = feat * (1.0 + gate * gamma) + gate * beta
        return out, prop, has_any


class GatedHintAdapter(nn.Module):
    """Adapter residual cho tầng decoder: căn màu đã lan ngữ nghĩa theo biên độ sáng L; trả 0 tuyệt đối khi k=0."""

    def __init__(self, ch: int, spatial_gate: bool = False):
        super().__init__()
        self.spatial_gate = spatial_gate
        mid = max(16, ch // 2)
        self.net = nn.Sequential(
            nn.Conv2d(ch + 3, mid, 3, padding=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, ch, 1, bias=False),
        )
        nn.init.zeros_(self.net[-1].weight)

    def forward(self, feat: torch.Tensor, prop: torch.Tensor, has_any: torch.Tensor) -> torch.Tensor:
        p = F.interpolate(prop, size=feat.shape[-2:], mode="bilinear", align_corners=False)
        gate = (has_any * p[:, 2:3]) if self.spatial_gate else has_any
        return feat + gate * self.net(torch.cat([feat, p], dim=1))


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
                 anneal_T: float = 0.38, hints: bool | str = False, clip_ctx: bool | str = False):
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
        # hints=True (decision 0014): gợi ý màu [a, b, mask] được chiếu bằng conv khởi tạo 0 rồi CỘNG vào
        # đặc trưng ở 4 tầng (encoder /2, /4; decoder /2, /1) → lúc khởi tạo G y hệt A2, nạp checkpoint cũ được.
        # H1 cho thấy lớp ở decoder /1 tạo "đường tắt" chép màu tại chỗ, không lan ra vùng (0014).
        # hints="deep" (H2): chỉ cộng vào encoder sâu /8, /16, /32; gợi ý được thu nhỏ có chuẩn hoá theo mask
        # (không bị pha loãng) → buộc G lan màu qua đặc trưng ngữ nghĩa thay vì chép pixel.
        # hints="attn" (H3): Cross-Attention + Null token + FiLM ở /8 và /16 + adapter decoder có cổng `has_any`
        # hints="attn_spatial" (H3b): như H3 nhưng cổng không gian `has_any * prop_conf` (vùng chưa chấm giữ 100% màu tự động).
        self.use_hints = bool(hints)
        self.hint_mode = hints if hints in ("deep", "attn", "attn_spatial") else "h1"
        if hints:
            def proj(c):
                m = nn.Conv2d(3, c, 3, padding=1)
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
                return m
            if self.hint_mode in ("attn", "attn_spatial"):
                sg = self.hint_mode == "attn_spatial"
                self.hint_s3 = HintCrossAttnFiLM(128, dim=64, spatial_gate=sg)
                self.hint_s4 = HintCrossAttnFiLM(256, dim=64, spatial_gate=sg)
                self.hint_ad2 = GatedHintAdapter(64, spatial_gate=sg)
                self.hint_ad1 = GatedHintAdapter(64, spatial_gate=sg)
                self.hint_ad0 = GatedHintAdapter(32, spatial_gate=sg)
            elif self.hint_mode == "deep":
                self.hint_s3, self.hint_s4, self.hint_b = proj(128), proj(256), proj(512)
            else:
                self.hint_s1, self.hint_s2, self.hint_d1, self.hint_d0 = proj(64), proj(64), proj(64), proj(32)
        if head == "cls":
            from ..abbins import Q, bin_centers

            self.cls_head = nn.Sequential(nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(True), nn.Conv2d(128, Q, 1))
            self.register_buffer("bins", bin_centers())
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.clip_ctx = ("clip_b16" if clip_ctx is True else clip_ctx) if clip_ctx else False
        if self.clip_ctx:
            self.clip_fuse_s4 = CLIPContextFusion(256, ctx_dim=768, mid=128)
            self.clip_fuse_b = CLIPContextFusion(512, ctx_dim=768, mid=128)
            self.register_buffer("clip_mean", torch.tensor(CLIP_MEAN).view(1, 3, 1, 1))
            self.register_buffer("clip_std", torch.tensor(CLIP_STD).view(1, 3, 1, 1))

    @torch.no_grad()
    def _extract_clip(self, L: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        vit = _get_frozen_clip(self.clip_ctx, L.device)
        x01 = ((L + 1.0) * 0.5).clamp(0.0, 1.0).repeat(1, 3, 1, 1)
        x224 = F.interpolate(x01, size=(224, 224), mode="bilinear", align_corners=False)
        x_clip = (x224 - self.clip_mean) / self.clip_std
        if L.device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                toks = vit.forward_features(x_clip)
        else:
            toks = vit.forward_features(x_clip)
        toks = toks.float()
        cls_tok = F.normalize(toks[:, 0], dim=-1)
        pt = F.normalize(toks[:, 1:], dim=-1)
        gs = int(round(pt.shape[1] ** 0.5))
        patch_map = pt.transpose(1, 2).reshape(L.shape[0], pt.shape[2], gs, gs)
        return cls_tok.to(L.dtype), patch_map.to(L.dtype)

    def logits(self, L, hint=None):
        """Chỉ cho head="cls": B×Q×H/4×W/4."""
        return self.cls_head(self._features(L, hint, upto_d2=True))

    def decode(self, logits, size):
        from ..abbins import annealed_mean

        ab = annealed_mean(logits, self.bins, self.anneal_T)
        return F.interpolate(ab, size=size, mode="bilinear", align_corners=False)

    def forward(self, L, hint=None):
        if self.head_type == "cls":
            return self.decode(self.logits(L, hint), L.shape[-2:])
        return self.head(self._features(L, hint))

    def _features(self, L, hint=None, upto_d2: bool = False):
        if self.use_hints and hint is None:
            hint = L.new_zeros(L.shape[0], 3, *L.shape[-2:])
        x = ((L + 1) / 2).repeat(1, 3, 1, 1)
        x = (x - self.mean) / self.std
        s1 = self.stem(x)
        if self.use_hints and self.hint_mode in ("attn", "attn_spatial"):
            s2 = self.l1(self.pool(s1))
            s3_raw = self.l2(s2)
            s3, prop3, has_any = self.hint_s3(s3_raw, hint)
            s4_raw = self.l3(s3)
            if self.clip_ctx:
                cls_tok, patch_map = self._extract_clip(L)
                s4_raw = self.clip_fuse_s4(s4_raw, cls_tok, patch_map)
            s4, prop4, has_any4 = self.hint_s4(s4_raw, hint)
            has_any = torch.maximum(has_any, has_any4)
            b = self.l4(s4)
            if self.clip_ctx:
                b = self.clip_fuse_b(b, cls_tok, patch_map)
            prop_hi = 0.5 * (prop3 + F.interpolate(prop4, size=prop3.shape[-2:], mode="bilinear", align_corners=False))
            y = self.d4(b, s4)
            y = self.attn(self.d3(y, s3))
            y = self.hint_ad2(self.d2(y, s2), prop_hi, has_any)
            if upto_d2:
                return y
            y = self.hint_ad1(self.d1(y, s1), prop_hi, has_any)
            y = self.hint_ad0(self.d0(y, L), prop_hi, has_any)
            return y
        if self.use_hints and self.hint_mode == "deep":
            s2 = self.l1(self.pool(s1))
            s3 = self.l2(s2)
            s3 = s3 + self.hint_s3(_pool_hint(hint, s3))
            s4 = self.l3(s3)
            if self.clip_ctx:
                cls_tok, patch_map = self._extract_clip(L)
                s4 = self.clip_fuse_s4(s4, cls_tok, patch_map)
            s4 = s4 + self.hint_s4(_pool_hint(hint, s4))
            b = self.l4(s4)
            if self.clip_ctx:
                b = self.clip_fuse_b(b, cls_tok, patch_map)
            b = b + self.hint_b(_pool_hint(hint, b))
            return self._decode_feats(b, s4, s3, s2, s1, L, upto_d2)
        if self.use_hints:
            h2, h4 = F.avg_pool2d(hint, 2), F.avg_pool2d(hint, 4)
            s1 = s1 + self.hint_s1(h2)
        s2 = self.l1(self.pool(s1))
        if self.use_hints:
            s2 = s2 + self.hint_s2(h4)
        s3 = self.l2(s2)
        s4 = self.l3(s3)
        if self.clip_ctx:
            cls_tok, patch_map = self._extract_clip(L)
            s4 = self.clip_fuse_s4(s4, cls_tok, patch_map)
        b = self.l4(s4)
        if self.clip_ctx:
            b = self.clip_fuse_b(b, cls_tok, patch_map)
        if not self.use_hints:
            return self._decode_feats(b, s4, s3, s2, s1, L, upto_d2)
        y = self.d4(b, s4)
        y = self.attn(self.d3(y, s3))
        y = self.d2(y, s2)
        if upto_d2:
            return y
        y = self.d1(y, s1)
        if self.use_hints:
            y = y + self.hint_d1(h2)
        y = self.d0(y, L)
        if self.use_hints:
            y = y + self.hint_d0(hint)
        return y

    def _decode_feats(self, b, s4, s3, s2, s1, L, upto_d2):
        y = self.d4(b, s4)
        y = self.attn(self.d3(y, s3))
        y = self.d2(y, s2)
        if upto_d2:
            return y
        return self.d0(self.d1(y, s1), L)


def _pool_hint(hint, feat):
    """Thu nhỏ [a, b, mask] về kích thước feat: ab = trung bình có trọng số mask, mask = 1 nếu ô có gợi ý."""
    p = F.adaptive_avg_pool2d(hint, feat.shape[-2:])
    m = p[:, 2:3]
    has = (m > 0).to(hint.dtype)
    return torch.cat([p[:, :2] / m.clamp_min(1e-6) * has, has], 1)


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
