"""Tiện ích tiền xử lý ảnh (dùng chung cho script COCO / ViCoW / test xuống cấp)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .color import is_grayscale

JPEG_KW = dict(quality=95, subsampling=0, optimize=True)  # 4:4:4 – giữ nguyên kênh màu


def resize_short(img: Image.Image, short: int) -> Image.Image:
    w, h = img.size
    r = short / min(w, h)
    return img.resize((max(short, round(w * r)), max(short, round(h * r))), Image.BICUBIC)


def center_crop(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    x, y = (w - size) // 2, (h - size) // 2
    return img.crop((x, y, x + size, y + size))


def process_one(src: Path, dst: Path, short: int, crop: bool, skip_gray: bool = True) -> str:
    """Trả về 'ok' | 'gray' | 'error:<msg>'."""
    try:
        img = Image.open(src)
        if img.mode not in ("RGB",):
            if skip_gray and img.mode in ("L", "LA", "1", "I", "I;16"):
                return "gray"
            img = img.convert("RGB")
        if skip_gray and is_grayscale(np.asarray(img)):
            return "gray"
        img = resize_short(img, short)
        if crop:
            img = center_crop(img, short)
        dst.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst, "JPEG", **JPEG_KW)
        return "ok"
    except Exception as e:  # noqa: BLE001
        return f"error:{e}"


def group_split(rows: list[dict], fracs: dict[str, float], seed: int,
                key_group: str = "group", key_strat: str = "category",
                forced: dict[str, str] | None = None) -> dict[str, str]:
    """Chia theo GROUP (ảnh cùng group luôn chung một tập), cân đối theo `key_strat`.

    rows: mỗi phần tử có ít nhất `key_group`, `key_strat`.
    fracs: tỉ lệ ảnh mong muốn cho các tập phụ, vd {"test": 0.15, "val": 0.05}; phần còn lại là "train".
    forced: {group: tập} – group bị ép vào một tập (vd ảnh có split=train trong manifest).
    Trả về {group: tên tập}. Group nhiều category được xếp theo category chiếm đa số.
    """
    import random
    from collections import Counter, defaultdict

    forced = forced or {}
    size, cats = Counter(), defaultdict(Counter)
    for r in rows:
        size[r[key_group]] += 1
        cats[r[key_group]][r[key_strat]] += 1
    by_strat = defaultdict(list)
    for g in sorted(size):
        by_strat[cats[g].most_common(1)[0][0]].append(g)

    out = dict(forced)
    rnd = random.Random(seed)
    for s in sorted(by_strat):
        groups = by_strat[s]
        rnd.shuffle(groups)
        total = sum(size[g] for g in groups)
        need = {k: f * total for k, f in fracs.items()}
        got = Counter()
        for g in groups:
            if g in out:
                got[out[g]] += size[g]
                continue
            # tập phụ còn thiếu nhiều nhất (theo tỉ lệ) và group không làm vượt quá 1,5 lần chỉ tiêu
            cand = [k for k in fracs if got[k] < need[k] and got[k] + size[g] <= max(1.5 * need[k], 1)]
            k = max(cand, key=lambda k: (need[k] - got[k]) / need[k]) if cand else "train"
            out[g] = k
            got[k] += size[g]
    return out
