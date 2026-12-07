"""Pipeline suy luận 2 stage + gợi ý màu tương tác dùng cho Demo Gradio và CLI.

Kết hợp:
  - Stage R (`RestorerPredictor`, tuỳ chọn): phục hồi kênh sáng L (xóa xước, bụi, nhiễu hạt, phai).
  - Stage C (`Pix2PixPredictor`, hỗ trợ v3oliu2x / Hint H3 / H3b): tô màu giữ tỉ lệ khung hình;
    0 điểm gợi ý = chế độ tự động 100%, >= 1 điểm gợi ý = lan màu ngữ nghĩa theo vùng.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage import color as skcolor

from .color import AB_SCALE, rgb_to_gray_L
from .predictors import Pix2PixPredictor, RestorerPredictor, compose

VN_COLOR_PRESETS: dict[str, str] = {
    "Quân phục bộ đội (ô-liu)": "#4D5F3C",
    "Quân phục K08 (rêu đậm)": "#34473A",
    "Cờ đỏ / Tiết quân hàm": "#C8232C",
    "Sao vàng / Phù hiệu": "#E2B93B",
    "Da người tự nhiên": "#D6A184",
    "Áo dài / Hải quân trắng": "#ECECE8",
    "Cây cỏ / Rừng núi": "#4E7438",
    "Bầu trời": "#78A7D4",
}


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_color_rgb(color_str: str) -> tuple[int, int, int]:
    """Đọc mã màu từ Gradio ColorPicker ('#4D5F3C', '#4D5F3CFF', 'rgb(r,g,b)', 'rgba(r,g,b,a)') → (R, G, B)."""
    s = color_str.strip()
    m = re.match(r"rgba?\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)", s, flags=re.IGNORECASE)
    if m:
        return tuple(int(np.clip(round(float(m.group(i))), 0, 255)) for i in (1, 2, 3))
    h = s.lstrip("#")
    if len(h) in (6, 8):
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    raise ValueError(f"Mã màu không hợp lệ: {color_str}")


def hex_to_ab_norm(hex_color: str) -> tuple[float, float]:
    """Chuyển mã màu hex/rgb ('#4D5F3C' hoặc 'rgba(...)') sang cặp (a, b) chuẩn hoá /110 trong Lab."""
    r, g, b = parse_color_rgb(hex_color)
    rgb = np.array([[[r, g, b]]], dtype=np.uint8)
    lab = skcolor.rgb2lab(rgb)[0, 0]
    a = float(np.clip(lab[1] / AB_SCALE, -1.0, 1.0))
    b = float(np.clip(lab[2] / AB_SCALE, -1.0, 1.0))
    return a, b


def draw_hint_markers(img_rgb: np.ndarray, hints: list[dict]) -> np.ndarray:
    """Vẽ các chấm gợi ý màu (viền trắng + lõi màu chọn) lên ảnh đầu vào để người dùng quan sát."""
    vis = img_rgb.copy()
    if not hints:
        return vis
    h, w = vis.shape[:2]
    r = max(5, min(h, w) // 55)
    for pt in hints:
        x, y = int(round(pt["x"])), int(round(pt["y"]))
        rgb = parse_color_rgb(pt["hex"])
        cv2.circle(vis, (x, y), r + 2, (255, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(vis, (x, y), r, rgb, -1, lineType=cv2.LINE_AA)
        cv2.circle(vis, (x, y), r + 2, (20, 20, 20), 1, lineType=cv2.LINE_AA)
    return vis


class HistoricalPhotoPipeline:
    """Bọc Stage R + Stage C cho suy luận thời gian thực trên ảnh lịch sử bất kỳ kích thước."""

    def __init__(
        self,
        colorizer_ckpt: str | Path,
        restorer_ckpt: str | Path | None = None,
        device: str = "auto",
        short: int = 286,
        max_restore_side: int = 1024,
    ):
        self.device = pick_device(device)
        self.restorer = RestorerPredictor(restorer_ckpt, device=self.device) if restorer_ckpt else None
        self.colorizer = Pix2PixPredictor(colorizer_ckpt, device=self.device, resize="keep", short=short)
        self.colorizer_path = Path(colorizer_ckpt)
        self.restorer_path = Path(restorer_ckpt) if restorer_ckpt else None
        self.max_restore_side = int(max_restore_side)

    @property
    def supports_hints(self) -> bool:
        return self.colorizer.supports_hints

    @property
    def has_restorer(self) -> bool:
        return self.restorer is not None

    def run(
        self,
        image: np.ndarray,
        use_restore: bool = True,
        hints: list[dict] | None = None,
        short: int | None = None,
    ) -> dict:
        """Nhận ảnh RGB/xám uint8 (H×W×3 hoặc H×W) → phục hồi kênh L (nếu bật) + tô màu (có/không gợi ý)."""
        t0 = time.perf_counter()
        if image.ndim == 2:
            rgb = np.stack([image] * 3, axis=-1)
        elif image.shape[2] == 4:
            rgb = image[..., :3]
        else:
            rgb = image
        rgb = np.ascontiguousarray(rgb.astype(np.uint8))
        h, w = rgb.shape[:2]
        L01 = rgb_to_gray_L(rgb)
        gray_in = compose(L01, np.zeros((h, w, 2), np.float32))

        used_restore = bool(use_restore and self.restorer is not None)
        if used_restore:
            if self.max_restore_side > 0 and max(h, w) > self.max_restore_side:
                scale = self.max_restore_side / max(h, w)
                rw, rh = max(32, round(w * scale)), max(32, round(h * scale))
                L_small = cv2.resize(L01, (rw, rh), interpolation=cv2.INTER_AREA)
                L_work = cv2.resize(self.restorer.predict_L(L_small), (w, h), interpolation=cv2.INTER_CUBIC)
                L_work = np.clip(L_work, 0.0, 1.0).astype(np.float32)
            else:
                L_work = self.restorer.predict_L(L01)
        else:
            L_work = L01
        restored_gray = compose(L_work, np.zeros((h, w, 2), np.float32))

        if short is not None:
            self.colorizer.short = int(short)

        pts = []
        if hints and self.supports_hints:
            ref_short = float(max(256, self.colorizer.short))
            for pt in hints:
                a, b = hex_to_ab_norm(pt["hex"])
                s_px = float(pt.get("size", 7))
                pts.append((float(pt["y"]) / h, float(pt["x"]) / w, s_px / ref_short, a, b))

        colorized = self.colorizer.predict(L_work, hints=pts if pts else None)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "gray_in": gray_in,
            "restored_gray": restored_gray,
            "colorized": colorized,
            "hint_overlay": draw_hint_markers(restored_gray if used_restore else gray_in, hints or []),
            "elapsed_ms": round(elapsed_ms, 1),
            "used_restore": used_restore,
            "n_hints": len(pts),
        }
