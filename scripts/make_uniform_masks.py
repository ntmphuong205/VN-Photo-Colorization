"""Sinh mặt nạ vùng quân phục ô-liu (tách khỏi cây cối nền) cho tập test `vn_test_bodoi_oliu.txt`.

Phương pháp: DeepLabV3-ResNet101 (lớp `person`, nở biên nhẹ để ôm trọn mũ cối)
giao với dải màu xanh ô-liu trong không gian Lab của ảnh gốc (loại da mặt, tóc đen, nền cây).
Xuất:
  - file nén `.npz` lưu mặt nạ nhị phân theo key `vn/quan_phuc/<stem>.jpg` (rất nhẹ, ~30–50 KB)
  - ảnh contact sheet kiểm tra trực quan toàn bộ 35 mặt nạ để duyệt bằng mắt.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from skimage import color as skcolor
from torchvision.models.segmentation import DeepLabV3_ResNet101_Weights, deeplabv3_resnet101

PERSON_CLASS = 15


def find_image(rel_path: str, roots: list[Path]) -> Path:
    for r in roots:
        p = r / rel_path
        if p.exists():
            return p
    raise FileNotFoundError(f"Không thấy {rel_path} trong {roots}")


@torch.no_grad()
def person_mask(model, preprocess, rgb: np.ndarray, dev: torch.device) -> np.ndarray:
    h, w = rgb.shape[:2]
    x = preprocess(Image.fromarray(rgb))[None].to(dev)
    logits = model(x)["out"]
    logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
    pred = logits.argmax(1)[0].cpu().numpy()
    m = (pred == PERSON_CLASS).astype(np.uint8)
    # Nở biên nhẹ (~3% cạnh ngắn) để ôm trọn vành mũ cối nếu segment hơi sát trán
    rad = max(3, min(h, w) // 45)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
    return cv2.dilate(m, k).astype(bool)


def uniform_mask_from_gt(rgb: np.ndarray, pmask: np.ndarray) -> np.ndarray:
    lab = skcolor.rgb2lab(rgb)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    chroma = np.hypot(a, b)
    hue = np.degrees(np.arctan2(b, a)) % 360.0
    # Quân phục bộ đội VN trong Lab có 2 dải thực tế:
    # - Ô-liu nắng ấm: a < -2.5, b > 0 (hue ~95°–175°)
    # - K08 xanh rêu đậm trong nhà / đèn lạnh: a < -2.5, b hơi âm (hue ~175°–225°, chroma >= 4)
    # Loại sạch da người (a > 0, hue 20°–75°), cờ/cầu vai đỏ (a > 10), áo trắng/đen (|a| < 2.5), quần xanh dương (hue > 235°)
    green = (a < -2.5) & (chroma > 4.0) & (hue >= 88.0) & (hue <= 225.0) & (L > 8.0) & (L < 85.0)
    m = (pmask & green).astype(np.uint8)
    # Lọc nhiễu hạt nhỏ, làm mịn vùng áo/mũ
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k3)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k3)
    # Bỏ thành phần liên thông quá nhỏ (< 25 px)
    num, lbl, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    clean = np.zeros_like(m, dtype=bool)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= 25:
            clean |= (lbl == i)
    return clean


def save_verify_sheet(items: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]], out_path: Path, cols: int = 5):
    tw, th = 280, 175
    rows = (len(items) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tw, rows * (th + 20)), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    for idx, (rel, rgb, pmask, umask) in enumerate(items):
        r, c = divmod(idx, cols)
        vis = rgb.astype(np.float32).copy()
        # Viền person mảnh màu xanh dương nhạt; vùng uniform phủ hồng tím bán trong suốt
        edge = cv2.morphologyEx(pmask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        vis[umask] = vis[umask] * 0.45 + np.array([255, 40, 200], np.float32) * 0.55
        vis[edge] = np.array([40, 220, 255], np.float32)
        im = Image.fromarray(np.clip(vis, 0, 255).astype(np.uint8))
        im.thumbnail((tw - 4, th - 4), Image.BICUBIC)
        x0, y0 = c * tw + 2, r * (th + 20) + 18
        canvas.paste(im, (x0 + (tw - 4 - im.width) // 2, y0 + (th - 4 - im.height) // 2))
        pct = 100.0 * umask.mean()
        draw.text((c * tw + 4, r * (th + 20) + 3), f"{Path(rel).stem} ({pct:.1f}%)", fill=(235, 235, 235))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True, type=Path, help="vn_test_bodoi_oliu.txt")
    ap.add_argument("--roots", nargs="+", required=True, type=Path, help="Các thư mục chứa vn/quan_phuc/...")
    ap.add_argument("--out", required=True, type=Path, help="File .npz đầu ra")
    ap.add_argument("--verify", type=Path, default=None, help="Ảnh contact sheet kiểm tra mặt nạ")
    a = ap.parse_args()

    dev = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    weights = DeepLabV3_ResNet101_Weights.DEFAULT
    model = deeplabv3_resnet101(weights=weights).to(dev).eval()
    preprocess = weights.transforms()

    rels = [ln.strip() for ln in a.list.read_text(encoding="utf-8").splitlines() if ln.strip()]
    masks: dict[str, np.ndarray] = {}
    vis_items = []
    low_cov = []
    for rel in rels:
        rgb = np.asarray(Image.open(find_image(rel, a.roots)).convert("RGB"))
        pm = person_mask(model, preprocess, rgb, dev)
        um = uniform_mask_from_gt(rgb, pm)
        pct = float(um.mean()) * 100.0
        if pct < 1.0:
            low_cov.append((rel, round(pct, 2), int(um.sum())))
        masks[rel] = um.astype(np.uint8)
        vis_items.append((rel, rgb, pm, um))

    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **masks)
    if a.verify is not None:
        save_verify_sheet(vis_items, a.verify)
    covs = [m.mean() * 100.0 for m in masks.values()]
    print(f"Saved {len(masks)} masks -> {a.out} ({a.out.stat().st_size / 1024:.1f} KB)")
    print(f"Coverage %: min={min(covs):.2f}, median={np.median(covs):.2f}, max={max(covs):.2f}")
    if low_cov:
        print("Low coverage (<1%):", low_cov)


if __name__ == "__main__":
    main()
