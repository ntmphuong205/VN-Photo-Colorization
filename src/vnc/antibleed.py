"""Hậu xử lý chống lem màu (demo): làm phẳng ab theo vùng siêu điểm ảnh.

Ý tưởng tham khảo từ đồ án "Sắc Việt" (Tungsohard/VIETNAMHISTORY, colorization/enhance.py),
cài đặt lại độc lập và rút gọn (không có nhánh SAM):

    1. SLIC trên kênh L → siêu điểm ảnh (vùng cùng độ sáng, bám biên).
    2. Điểm ảnh càng gần biên Canny càng kém tin cậy (màu ở đó hay là màu lem).
    3. Mỗi vùng lấy màu ab từ các điểm tin cậy của nó; vùng thiếu điểm tin cậy
       mượn màu từ vùng kề có độ sáng tương tự (lan truyền trên đồ thị kề,
       trọng số exp theo chênh lệch L) — không bao giờ mượn qua biên sáng/tối.
    4. Trộn màu vùng với màu gốc (điểm gần biên lấy hẳn màu vùng), rồi guided
       filter theo L để ranh giới vùng bám lại biên thật ở độ phân giải gốc.

Chỉ đụng ab, giữ nguyên L nên không đổi chi tiết ảnh. Dùng ở khâu suy luận/demo,
không tham gia huấn luyện hay benchmark trừ khi nêu rõ.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import sparse
from skimage.segmentation import slic


def _guided(guide01: np.ndarray, src: np.ndarray, radius: int, eps: float = 1e-4) -> np.ndarray:
    """Guided filter (He et al.) một kênh; guide trong [0,1]."""
    k = (2 * radius + 1, 2 * radius + 1)
    m_g = cv2.boxFilter(guide01, -1, k)
    m_s = cv2.boxFilter(src, -1, k)
    cov = cv2.boxFilter(guide01 * src, -1, k) - m_g * m_s
    var = cv2.boxFilter(guide01 * guide01, -1, k) - m_g * m_g
    a = cov / (var + eps)
    b = m_s - a * m_g
    return cv2.boxFilter(a, -1, k) * guide01 + cv2.boxFilter(b, -1, k)


def smooth_ab(L01: np.ndarray, ab: np.ndarray, strength: float = 0.65,
              sigma_l: float = 6.0, bleed_px: float = 5.0, iters: int = 15) -> np.ndarray:
    """Trả về ab đã khử lem. L01: HxW [0,1]; ab: HxWx2 đơn vị Lab (±110).

    strength: 0 = giữ nguyên, 1 = thay hẳn bằng màu vùng. 0.6–0.7 là hợp lý.
    """
    if strength <= 0:
        return ab
    H, W = L01.shape
    L01 = L01.astype(np.float32)
    ab = ab.astype(np.float32)

    # Bản làm việc ≤ ~1MP cho SLIC/đồ thị chạy nhanh.
    s = min(1.0, 1000.0 / max(H, W))
    wl = cv2.resize(L01, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1.0 else L01
    wab = cv2.resize(ab, (wl.shape[1], wl.shape[0]), interpolation=cv2.INTER_AREA) if s < 1.0 else ab

    labels = slic(wl, n_segments=max(200, wl.size // 300), compactness=0.08,
                  channel_axis=None, start_label=0, enforce_connectivity=True)
    n = int(labels.max()) + 1
    flat = labels.ravel()

    # Độ tin cậy: xa biên Canny thì tin, sát biên thì không (màu lem).
    u8 = np.clip(wl * 255.0, 0, 255).astype(np.uint8)
    edges = cv2.Canny(u8, 30, 90)
    dist = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    conf = np.clip(dist / max(bleed_px * s, 2.0), 0.0, 1.0) ** 2 + 1e-4

    cnt = np.maximum(np.bincount(flat, minlength=n), 1)
    seg_l = np.bincount(flat, weights=wl.ravel(), minlength=n) / cnt * 100.0
    w_conf = conf.ravel()
    anchor_w = np.bincount(flat, weights=w_conf, minlength=n)
    anchor_ab = np.stack([np.bincount(flat, weights=wab[..., c].ravel() * w_conf, minlength=n)
                          for c in range(2)], axis=1) / anchor_w[:, None]
    anchor = anchor_w / cnt

    # Đồ thị kề giữa siêu điểm ảnh, trọng số theo độ giống độ sáng.
    pairs = np.concatenate([
        np.stack([labels[:, :-1].ravel(), labels[:, 1:].ravel()], axis=1),
        np.stack([labels[:-1, :].ravel(), labels[1:, :].ravel()], axis=1),
    ])
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    pairs = np.unique(np.sort(pairs, axis=1), axis=0)
    w = np.exp(-((seg_l[pairs[:, 0]] - seg_l[pairs[:, 1]]) / sigma_l) ** 2)
    graph = sparse.csr_matrix(
        (np.concatenate([w, w]),
         (np.concatenate([pairs[:, 0], pairs[:, 1]]), np.concatenate([pairs[:, 1], pairs[:, 0]]))),
        shape=(n, n))
    deg = np.asarray(graph.sum(axis=1)).ravel() + 1e-6

    vals, trust = anchor_ab.copy(), anchor.copy()
    for _ in range(iters):
        num = anchor[:, None] * anchor_ab + graph @ (trust[:, None] * vals)
        den = np.maximum(anchor + graph @ trust, 1e-6)
        vals = num / den[:, None]
        trust = np.maximum(anchor, 0.9 * (graph @ trust) / deg)

    region_ab = vals[labels]
    mix = np.maximum(strength, 1.0 - conf)[..., None]
    w_out = wab + mix * (region_ab - wab)
    out = cv2.resize(w_out, (W, H), interpolation=cv2.INTER_LINEAR) if s < 1.0 else w_out
    radius = max(1, round(1.0 / s))
    return np.stack([_guided(L01, out[..., c].astype(np.float32), radius)
                     for c in range(2)], axis=-1).astype(np.float32)


def smooth_rgb(rgb_u8: np.ndarray, strength: float = 0.65) -> np.ndarray:
    """Tiện ích cho demo: nhận/trả RGB uint8, chỉ khử lem kênh màu."""
    from skimage import color as skcolor
    lab = skcolor.rgb2lab(rgb_u8.astype(np.float64) / 255.0)
    ab = smooth_ab((lab[..., 0] / 100.0).astype(np.float32), lab[..., 1:].astype(np.float32),
                   strength=strength)
    lab_out = np.concatenate([lab[..., :1], ab.astype(np.float64)], axis=-1)
    rgb = np.clip(skcolor.lab2rgb(lab_out), 0, 1)
    return (rgb * 255 + 0.5).astype(np.uint8)
