"""Giao diện chung cho các colorizer (stage C).

Mọi predictor nhận kênh sáng L01 (HxW float32, = L_Lab / 100, trong [0, 1]) và trả
về RGB uint8 HxWx3 cùng kích thước. Kênh L của ảnh đầu ra luôn là L đầu vào: model
chỉ dự đoán ab (đúng thiết kế ghép ab với L full-res).

Thêm model mới: viết lớp có `predict(L01)` rồi đăng ký trong `build_predictor`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from skimage import color as skcolor

ROOT = Path(__file__).resolve().parents[2]


def compose(L01: np.ndarray, ab: np.ndarray) -> np.ndarray:
    """L01 HxW + ab (Lab đơn vị gốc, HxWx2) -> RGB uint8."""
    lab = np.concatenate([L01[..., None] * 100.0, ab], axis=-1).astype(np.float64)
    return (np.clip(skcolor.lab2rgb(lab), 0, 1) * 255 + 0.5).astype(np.uint8)


class GrayPredictor:
    """Baseline kiểm tra: ab = 0 (ảnh xám). Dùng để kiểm tra script đánh giá."""

    name = "gray"

    def predict(self, L01: np.ndarray) -> np.ndarray:
        return compose(L01, np.zeros((*L01.shape, 2), np.float32))


class DDColorPredictor:
    """DDColor pretrained (Hugging Face `piddnad/<variant>`), suy luận ở `input_size`.

    Tái hiện ColorizationPipeline của repo DDColor nhưng nhận thẳng L (tránh lượng tử
    hoá qua BGR uint8): L resize -> RGB xám -> model -> ab -> upsample -> ghép L gốc.
    """

    def __init__(self, variant: str = "ddcolor_paper_tiny", device="cpu", input_size: int = 512,
                 repo: str | Path | None = None, ckpt: str | Path | None = None, name: str | None = None):
        repo = Path(repo or ROOT / "third_party" / "DDColor")
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from ddcolor import DDColor
        from huggingface_hub import PyTorchModelHubMixin

        class DDColorHF(DDColor, PyTorchModelHubMixin):
            def __init__(self, config=None, **kwargs):
                if isinstance(config, dict):
                    kwargs = {**config, **kwargs}
                super().__init__(**kwargs)

        self.name = name or variant
        self.device = torch.device(device)
        self.input_size = input_size
        self.model = DDColorHF.from_pretrained(f"piddnad/{variant}").to(self.device)
        if ckpt is not None:
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
            self.model.load_state_dict(ck["G"] if "G" in ck else ck)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, L01: np.ndarray) -> np.ndarray:
        h, w = L01.shape
        s = self.input_size
        Lt = torch.from_numpy(L01)[None, None].float()
        Ls = F.interpolate(Lt, size=(s, s), mode="bilinear", align_corners=False)[0, 0].numpy()
        lab = np.stack([Ls * 100.0, np.zeros_like(Ls), np.zeros_like(Ls)], -1).astype(np.float64)
        gray_rgb = np.clip(skcolor.lab2rgb(lab), 0, 1).astype(np.float32)
        x = torch.from_numpy(gray_rgb.transpose(2, 0, 1))[None].to(self.device)
        ab = self.model(x).float().cpu()  # 1×2×s×s, đơn vị Lab
        ab = F.interpolate(ab, size=(h, w), mode="bilinear", align_corners=False)[0]
        return compose(L01, ab.numpy().transpose(1, 2, 0))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())


class Pix2PixPredictor:
    """Generator pix2pix đã train (G_final.pt). Suy luận ở `size` (256) rồi upsample ab.

    mode="paper": G ở chế độ train như paper (dropout bật, BatchNorm theo thống kê của
    chính ảnh test, batch 1) – đúng giao thức của paper/repo gốc.
    mode="eval" : G.eval() (dropout tắt, BN dùng running stats).
    """

    def __init__(self, ckpt: str | Path, device="cpu", mode: str | None = None, name: str | None = None,
                 resize: str = "square", short: int | None = None, anneal_T: float | None = None):
        from .models.pix2pix import load_generator

        self.device = torch.device(device)
        self.G, cfg = load_generator(ckpt, self.device)
        self.size = cfg["data"]["size"]
        # resize="square": ép ảnh về size×size (cách cũ – méo tỉ lệ, lệch với lúc train: train cắt ô vuông
        #                  từ ảnh giữ tỉ lệ). resize="keep": giữ tỉ lệ, cạnh ngắn = `short` (mặc định = size),
        #                  làm tròn về bội số 32 – chỉ cho G fully-convolutional (resnet34_unet). Xem 0013.
        self.resize = resize if cfg["model"].get("netG") == "resnet34_unet" else "square"
        self.short = short or self.size
        self.mode = mode or cfg["model"].get("infer_mode", "paper")
        self.name = name or cfg.get("name", "pix2pix")
        if anneal_T is not None and hasattr(self.G, "anneal_T"):  # head phân loại: T giải mã (0012/0013)
            self.G.anneal_T = anneal_T
        self.G.train() if self.mode == "paper" else self.G.eval()

    @property
    def supports_hints(self) -> bool:
        return getattr(self.G, "use_hints", False)

    @torch.no_grad()
    def predict(self, L01: np.ndarray, hints=None) -> np.ndarray:
        """hints: danh sách điểm (y01, x01, s01, a, b) từ vnc.hints.sample_points – chỉ khi supports_hints."""
        h, w = L01.shape
        s = self.size
        Lt = torch.from_numpy(L01)[None, None].float().to(self.device) * 2.0 - 1.0  # L/50-1
        if self.resize == "keep":
            r = self.short / min(h, w)
            hs, ws = (max(32, round(x * r / 32) * 32) for x in (h, w))
        else:
            hs, ws = s, s
        Ls = F.interpolate(Lt, size=(hs, ws), mode="bilinear", align_corners=False)
        if self.supports_hints:
            from .hints import rasterize

            hint = torch.from_numpy(rasterize(hints or [], hs, ws))[None].to(self.device)
            ab = self.G(Ls, hint).float() * 110.0
        else:
            ab = self.G(Ls).float() * 110.0
        ab = F.interpolate(ab, size=(h, w), mode="bilinear", align_corners=False)[0].cpu()
        return compose(L01, ab.numpy().transpose(1, 2, 0))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.G.parameters())


class RestorerPredictor:
    """Stage R độc lập: phục hồi kênh sáng L01 (H×W, [0, 1]) → L01_hat; trả về ảnh xám RGB uint8."""

    def __init__(self, ckpt: str | Path, device="cpu", name: str | None = None):
        from .models.restorer import load_restorer

        self.device = torch.device(device)
        self.R, cfg = load_restorer(ckpt, self.device)
        self.name = name or cfg.get("name", "restorer")

    @torch.no_grad()
    def predict_L(self, L01: np.ndarray) -> np.ndarray:
        Lt = torch.from_numpy(L01)[None, None].float().to(self.device) * 2.0 - 1.0
        out = self.R(Lt)[0, 0].float().cpu().numpy() * 0.5 + 0.5
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    def predict(self, L01: np.ndarray) -> np.ndarray:
        return compose(self.predict_L(L01), np.zeros((*L01.shape, 2), np.float32))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.R.parameters())


class TwoStagePredictor:
    """Kiến trúc 2 stage đầy đủ (decision 0001): Stage R (phục hồi L) → Stage C (tô màu L_hat → ab)."""

    def __init__(self, restorer_ckpt: str | Path, colorizer_spec: str, device="cpu",
                 name: str | None = None, **colorizer_kw):
        self.restorer = RestorerPredictor(restorer_ckpt, device=device)
        self.colorizer = build_predictor(colorizer_spec, device=device, **colorizer_kw)
        self.name = name or f"r+{self.colorizer.name}"

    @property
    def supports_hints(self) -> bool:
        return getattr(self.colorizer, "supports_hints", False)

    def predict(self, L01: np.ndarray, hints=None) -> np.ndarray:
        L_hat = self.restorer.predict_L(L01)
        if hints is not None and self.supports_hints:
            return self.colorizer.predict(L_hat, hints=hints)
        return self.colorizer.predict(L_hat)

    def n_params(self) -> int:
        return self.restorer.n_params() + (self.colorizer.n_params() if hasattr(self.colorizer, "n_params") else 0)


def build_predictor(spec: str, device="cpu", **kw):
    """spec: 'gray' | 'ddcolor_paper_tiny' | '[nhãn=]pix2pix:<ckpt>[?T=f]' |
    '[nhãn=]restorer:<R_ckpt>' | '[nhãn=]two_stage:<R_ckpt>::<colorizer_spec>'.
    """
    label, _, body = spec.partition("=")  # tách ở '=' ĐẦU TIÊN (đường dẫn có thể chứa '?T=')
    if not body:
        label, body = "", label
    if body == "gray":
        return GrayPredictor()
    if body.startswith("restorer:"):
        return RestorerPredictor(body.split(":", 1)[1], device=device, name=label or None)
    if body.startswith("two_stage:"):
        rest = body.split(":", 1)[1]
        r_ckpt, inner = rest.split("::", 1)
        return TwoStagePredictor(r_ckpt, inner, device=device, name=label or None, **kw)
    if body.startswith("ddcolor"):
        # Hỗ trợ: 'ddcolor_paper_tiny' hoặc '<nhãn>=ddcolor_paper_tiny:<ckpt>[?size=256]'
        variant, _, ckpt_part = body.partition(":")
        dd_kw = {k: v for k, v in kw.items() if k in ("input_size", "repo")}
        if ckpt_part:
            if "?size=" in ckpt_part:
                ckpt_part, sz = ckpt_part.split("?size=", 1)
                dd_kw["input_size"] = int(sz)
            dd_kw["ckpt"] = ckpt_part
        return DDColorPredictor(variant, device=device, name=label or None, **dd_kw)
    if body.startswith("pix2pix:"):
        path = body.split(":", 1)[1]
        if "?T=" in path:  # '<nhãn>=pix2pix:<ckpt>?T=0.2' – đổi T giải mã của head phân loại
            path, t = path.split("?T=")
            kw["anneal_T"] = float(t)
        return Pix2PixPredictor(path, device=device, name=label or None, **kw)
    raise ValueError(f"Model không hỗ trợ: {spec}")
