"""Metric đánh giá chung cho mọi model (specs/decisions/0001, mục metric).

Theo ảnh (trên RGB uint8 cùng kích thước):
    psnr, ssim          – trên RGB
    psnr_L, ssim_L      – trên kênh L (đo chất lượng phục hồi / giữ cấu trúc)
    cf_pred, cf_gt      – colorfulness Hasler–Süsstrunk (2003)
    dcf                 – |cf_pred − cf_gt|  (metric màu chính)
    lpips               – AlexNet, đầu vào [-1, 1]
    hue_acc             – trên pixel GT có màu rõ (chroma > 15): tỉ lệ pixel dự đoán có màu (chroma > 7)
                          và lệch hue < 30°. Đo "tô đúng màu đồ vật" mà LPIPS/CF không bắt (0012)
    green_acc           – trên pixel GT xanh lá (hue 105–170°, chroma > 12): tỉ lệ dự đoán ra xanh lá
                          (hue 95–180°, chroma > 7). NaN nếu ảnh có < 0,5% pixel xanh lá
Theo tập:
    fid (chỉ khi n ≥ 2000), kid  – torchmetrics + torch-fidelity
    mean và khoảng tin cậy bootstrap 95% cho mọi metric theo ảnh
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from skimage import color as skcolor
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

FID_MIN_N = 2000


def colorfulness(rgb: np.ndarray) -> float:
    r, g, b = [rgb[..., i].astype(np.float64) for i in range(3)]
    rg = r - g
    yb = 0.5 * (r + g) - b
    std = np.sqrt(rg.std() ** 2 + yb.std() ** 2)
    mean = np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    return float(std + 0.3 * mean)


def hue_metrics(lab_pred: np.ndarray, lab_gt: np.ndarray) -> dict[str, float]:
    ap, bp = lab_pred[..., 1], lab_pred[..., 2]
    ag, bg = lab_gt[..., 1], lab_gt[..., 2]
    cp, cg = np.hypot(ap, bp), np.hypot(ag, bg)
    hp, hg = np.degrees(np.arctan2(bp, ap)) % 360, np.degrees(np.arctan2(bg, ag)) % 360
    out = {}
    m = cg > 15
    if m.sum() >= 100:
        dh = np.abs((hp - hg + 180) % 360 - 180)
        out["hue_acc"] = float(((cp > 7) & (dh < 30))[m].mean())
    else:
        out["hue_acc"] = float("nan")
    g = (cg > 12) & (hg >= 105) & (hg <= 170)
    if g.mean() >= 0.005:
        out["green_acc"] = float(((cp > 7) & (hp >= 95) & (hp <= 180))[g].mean())
    else:
        out["green_acc"] = float("nan")
    return out


def masked_color_metrics(lab_pred: np.ndarray, lab_gt: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Đo đúng màu riêng trong mặt nạ đối tượng (vd vùng áo/mũ quân phục, tách khỏi cây cỏ nền)."""
    h, w = lab_gt.shape[:2]
    m = mask.astype(np.uint8)
    if m.shape != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    mb = m > 0
    if mb.sum() < 25:
        return {"mask_hue_acc": float("nan"), "mask_green_acc": float("nan"), "mask_de_ab": float("nan")}
    ap, bp = lab_pred[..., 1], lab_pred[..., 2]
    ag, bg = lab_gt[..., 1], lab_gt[..., 2]
    cp, cg = np.hypot(ap, bp), np.hypot(ag, bg)
    hp, hg = np.degrees(np.arctan2(bp, ap)) % 360, np.degrees(np.arctan2(bg, ag)) % 360
    dh = np.abs((hp - hg + 180) % 360 - 180)
    out = {"mask_de_ab": float(np.hypot(ap[mb] - ag[mb], bp[mb] - bg[mb]).mean())}
    mc = mb & (cg > 4)
    out["mask_hue_acc"] = float(((cp > 4) & (dh < 30))[mc].mean()) if mc.sum() >= 25 else float("nan")
    mg = mb & (ag < -2.5) & (cg > 4) & (hg >= 88) & (hg <= 225)
    out["mask_green_acc"] = float(((ap < -2.0) & (cp > 4) & (hp >= 85) & (hp <= 230))[mg].mean()) if mg.sum() >= 25 else float("nan")
    return out


def per_image(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float]:
    assert pred.shape == gt.shape and pred.dtype == np.uint8, (pred.shape, gt.shape, pred.dtype)
    lab_p, lab_g = skcolor.rgb2lab(pred), skcolor.rgb2lab(gt)
    Lp, Lg = lab_p[..., 0], lab_g[..., 0]
    cfp, cfg = colorfulness(pred), colorfulness(gt)
    out = {
        "psnr": peak_signal_noise_ratio(gt, pred, data_range=255),
        "ssim": structural_similarity(gt, pred, channel_axis=-1, data_range=255),
        "psnr_L": peak_signal_noise_ratio(Lg, Lp, data_range=100),
        "ssim_L": structural_similarity(Lg, Lp, data_range=100),
        "cf_pred": cfp,
        "cf_gt": cfg,
        "dcf": abs(cfp - cfg),
        **hue_metrics(lab_p, lab_g),
    }
    if mask is not None:
        out.update(masked_color_metrics(lab_p, lab_g, mask))
    return out


def to_tensor(rgb: np.ndarray) -> torch.Tensor:
    """uint8 HxWx3 -> float 1x3xHxW trong [0, 1]."""
    return torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255.0


class SetMetrics:
    """Tích luỹ metric theo ảnh + LPIPS + FID/KID cho một (model, tập test)."""

    def __init__(self, device: str | torch.device = "cpu", lpips_net=None, fid_kid: bool = True):
        self.device = torch.device(device)
        self.rows: list[dict] = []
        self.lpips = lpips_net
        self.fid = self.kid = None
        # MPS không hỗ trợ float64 mà FID cần -> tính FID/KID trên CPU khi dùng MPS
        self.fid_device = torch.device("cpu") if self.device.type == "mps" else self.device
        if fid_kid:
            from torchmetrics.image.fid import FrechetInceptionDistance
            from torchmetrics.image.kid import KernelInceptionDistance

            self.fid = FrechetInceptionDistance(feature=2048, normalize=True).to(self.fid_device)
            self.kid = KernelInceptionDistance(subset_size=100, normalize=True).to(self.fid_device)

    @torch.no_grad()
    def add(self, name: str, pred: np.ndarray, gt: np.ndarray, mask: np.ndarray | None = None):
        row = {"file": name, **per_image(pred, gt, mask=mask)}
        p, g = to_tensor(pred).to(self.device), to_tensor(gt).to(self.device)
        if self.lpips is not None:
            row["lpips"] = float(self.lpips(p * 2 - 1, g * 2 - 1).item())
        if self.fid is not None:
            # Inception nhận 299×299; torchmetrics tự resize
            gf, pf = g.to(self.fid_device), p.to(self.fid_device)
            self.fid.update(gf, real=True)
            self.fid.update(pf, real=False)
            self.kid.update(gf, real=True)
            self.kid.update(pf, real=False)
        self.rows.append(row)

    def summary(self, n_boot: int = 1000, seed: int = 2026) -> dict:
        keys = list(dict.fromkeys(k for r in self.rows for k in r if k != "file"))
        rng = np.random.default_rng(seed)
        n = len(self.rows)
        idx = rng.integers(0, n, (n_boot, n))
        out = {"n": n}
        for k in keys:
            v = np.array([r.get(k, float("nan")) for r in self.rows], dtype=np.float64)
            ok = ~np.isnan(v)  # hue_acc/green_acc có thể NaN khi ảnh không có pixel phù hợp
            if not ok.any():
                out[k] = {"mean": None, "n": 0}
                continue
            with np.errstate(all="ignore"):
                boots = np.nanmean(v[idx], axis=1)
            out[k] = {"mean": float(np.nanmean(v)), "ci95": [float(np.nanpercentile(boots, 2.5)),
                                                            float(np.nanpercentile(boots, 97.5))]}
            if not ok.all():
                out[k]["n"] = int(ok.sum())
        if self.kid is not None and n >= 2:
            self.kid.subset_size = min(self.kid.subset_size, n)
            km, ks = self.kid.compute()
            out["kid"] = {"mean": float(km), "std": float(ks)}
        if self.fid is not None:
            out["fid"] = float(self.fid.compute()) if n >= FID_MIN_N else None
            if n < FID_MIN_N:
                out["fid_note"] = f"bỏ qua FID: n={n} < {FID_MIN_N} (không đáng tin)"
        return out


def make_lpips(device):
    import lpips

    return lpips.LPIPS(net="alex", verbose=False).to(device).eval()
