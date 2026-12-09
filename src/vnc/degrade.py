"""Giả lập ảnh cũ bị xuống cấp trên kênh sáng (ảnh xám float [0,1], HxW).

Thứ tự (specs/decisions/0001, mô hình xuống cấp bậc cao kiểu Real-ESRGAN/BOPBTL):
    blur -> phai/giảm tương phản -> nhiễu hạt -> xước + đốm bụi -> JPEG

Mỗi bước được bật ngẫu nhiên. Có thêm các kiểu hư hỏng CHỈ dùng ở test
(`HOLDOUT_KINDS`) để đo khả năng tổng quát sang kiểu hỏng chưa thấy khi train.

Tính tái lập: truyền `np.random.Generator`; với tập test dùng `seed_for(path)`
để mỗi ảnh có seed riêng, không phụ thuộc thứ tự xử lý.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import cv2
import numpy as np

TRAIN_KINDS = ("blur", "fade", "grain", "scratch", "dust", "jpeg")
HOLDOUT_KINDS = ("stain", "vignette")


def seed_for(key: str, base_seed: int = 2026) -> int:
    h = hashlib.sha256(f"{base_seed}:{key}".encode()).hexdigest()
    return int(h[:8], 16)


# ------------------------------------------------------------ từng bước ---
def blur(img, rng):
    if rng.random() < 0.5:
        sigma = rng.uniform(0.5, 2.0)
        return cv2.GaussianBlur(img, (0, 0), sigma)
    # defocus: kernel hình đĩa
    r = int(rng.integers(1, 4))
    k = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
    cv2.circle(k, (r, r), r, 1.0, -1)
    k /= k.sum()
    return cv2.filter2D(img, -1, k)


def fade(img, rng):
    """Giảm tương phản + nâng nền (ảnh phai) + gamma."""
    contrast = rng.uniform(0.5, 0.9)
    lift = rng.uniform(0.0, 0.15)
    gamma = rng.uniform(0.8, 1.25)
    out = img ** gamma
    out = (out - 0.5) * contrast + 0.5 + lift
    return np.clip(out, 0, 1)


def grain(img, rng):
    """Nhiễu Gaussian + hạt phim phụ thuộc cường độ, có độ thô (kích thước hạt)."""
    h, w = img.shape
    sigma = rng.uniform(0.01, 0.06)
    scale = rng.choice([1, 1, 2])
    noise = rng.normal(0, 1, (h // scale + 1, w // scale + 1)).astype(np.float32)
    if scale > 1:
        noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_LINEAR)
    noise = noise[:h, :w]
    # hạt phim rõ hơn ở vùng trung tính
    amp = sigma * (0.5 + 2.0 * img * (1 - img))
    return np.clip(img + amp * noise, 0, 1)


def scratch(img, rng):
    """Vết xước: đường mảnh gần dọc hoặc đường cong ngẫu nhiên, sáng hoặc tối."""
    h, w = img.shape
    out = img.copy()
    mask = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(1, 8))):
        thick = int(rng.integers(1, 3))
        if rng.random() < 0.6:  # xước dọc (phim)
            x0 = int(rng.integers(0, w))
            x1 = int(np.clip(x0 + rng.integers(-w // 20 - 1, w // 20 + 1), 0, w - 1))
            y0, y1 = int(rng.integers(0, h // 3)), int(rng.integers(2 * h // 3, h))
            cv2.line(mask, (x0, y0), (x1, y1), 1.0, thick)
        else:  # xước cong (ảnh giấy)
            pts = np.cumsum(rng.normal(0, w / 25, (int(rng.integers(3, 7)), 2)), axis=0)
            pts += np.array([rng.integers(0, w), rng.integers(0, h)])
            cv2.polylines(mask, [pts.astype(np.int32)], False, 1.0, thick)
    mask = cv2.GaussianBlur(mask, (0, 0), 0.6)
    val = 1.0 if rng.random() < 0.7 else 0.0
    strength = rng.uniform(0.5, 1.0)
    return out * (1 - strength * mask) + val * strength * mask


def dust(img, rng):
    """Đốm bụi / lỗ nhỏ."""
    h, w = img.shape
    mask = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(5, 60))):
        c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        r = int(rng.integers(1, 3))
        cv2.circle(mask, c, r, float(rng.uniform(0.5, 1.0)), -1)
    val = 1.0 if rng.random() < 0.5 else 0.0
    return img * (1 - mask) + val * mask


def jpeg(img, rng):
    q = int(rng.integers(30, 90))
    u8 = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0


# ---- chỉ dùng ở test (holdout) ----
def stain(img, rng):
    """Vết ố loang lổ: vùng sáng/tối mềm, tần số thấp."""
    h, w = img.shape
    low = rng.normal(0, 1, (max(h // 32, 2), max(w // 32, 2))).astype(np.float32)
    low = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)
    low = (low - low.min()) / (np.ptp(low) + 1e-6)
    blot = np.clip((low - rng.uniform(0.6, 0.8)) * 4, 0, 1)
    tone = rng.uniform(0.7, 0.95)
    return img * (1 - blot) + (img * 0.6 + tone * 0.4) * blot


def vignette(img, rng):
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    k = rng.uniform(0.2, 0.5)
    return np.clip(img * (1 - k * np.clip(d - 0.4, 0, None)), 0, 1)


OPS = {
    "blur": blur, "fade": fade, "grain": grain, "scratch": scratch,
    "dust": dust, "jpeg": jpeg, "stain": stain, "vignette": vignette,
}
ORDER = ("blur", "fade", "stain", "vignette", "grain", "scratch", "dust", "jpeg")


@dataclass
class Degrader:
    """Áp dụng ngẫu nhiên các bước hư hỏng theo thứ tự cố định.

    p: xác suất bật mỗi bước. Luôn bật ít nhất một bước.
    """
    kinds: tuple[str, ...] = TRAIN_KINDS
    p: dict[str, float] = field(default_factory=lambda: {
        "blur": 0.5, "fade": 0.6, "grain": 0.7, "scratch": 0.4, "dust": 0.4,
        "jpeg": 0.5, "stain": 0.5, "vignette": 0.5,
    })

    def __call__(self, gray: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, list[str]]:
        img = gray.astype(np.float32)
        active = [k for k in ORDER if k in self.kinds and rng.random() < self.p[k]]
        if not active:
            active = [str(rng.choice(self.kinds))]
            active.sort(key=ORDER.index)
        for k in active:
            img = OPS[k](img, rng)
        return np.clip(img, 0, 1).astype(np.float32), active


def make_test_degrader() -> Degrader:
    """Degrader cho tập test: kiểu train + kiểu holdout."""
    return Degrader(kinds=TRAIN_KINDS + HOLDOUT_KINDS)
