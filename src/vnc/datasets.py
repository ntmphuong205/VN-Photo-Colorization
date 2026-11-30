"""Dataset PyTorch cho tô màu (stage C) và phục hồi (stage R).

Đọc danh sách file từ `data/splits/*.txt` (đường dẫn tương đối so với `root`).
Mỗi mẫu trả về:
    L       1×H×W  – kênh sáng sạch, chuẩn hoá [-1, 1] (đích của stage R)
    L_in    1×H×W  – đầu vào model: L sạch hoặc L đã xuống cấp (xác suất degrade_p)
    ab      2×H×W  – kênh màu chuẩn hoá (đích của stage C)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .color import L_SCALE, rgb_to_lab
from .degrade import Degrader


def read_list(path: str | Path) -> list[str]:
    return [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip()]


class ColorizationDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        files: list[str] | str | Path,
        size: int = 256,
        train: bool = True,
        degrade_p: float = 0.0,
        degrader: Degrader | None = None,
        seed: int = 2026,
        load_size: int | None = None,
        hints: dict | None = None,
    ):
        self.root = Path(root)
        self.files = read_list(files) if isinstance(files, (str, Path)) else list(files)
        self.size = size
        self.train = train
        self.degrade_p = degrade_p
        self.degrader = degrader or Degrader()
        self.seed = seed
        # jitter kiểu pix2pix: phóng cạnh ngắn lên load_size (vd 286) rồi random-crop `size`
        self.load_size = load_size if (train and load_size) else size
        # Gợi ý màu (0014): {"p0": 0.5, "p": 0.125, "k_max": 32}; eval: 0 gợi ý (chế độ tự động)
        self.hints = hints

    def __len__(self):
        return len(self.files)

    def _load(self, idx, rng):
        img = Image.open(self.root / self.files[idx]).convert("RGB")
        w, h = img.size
        s, ls = self.size, self.load_size
        if min(w, h) != ls:  # cạnh ngắn về `load_size`
            r = ls / min(w, h)
            img = img.resize((max(ls, round(w * r)), max(ls, round(h * r))), Image.BICUBIC)
            w, h = img.size
        if self.train:
            x, y = int(rng.integers(0, w - s + 1)), int(rng.integers(0, h - s + 1))
        else:
            x, y = (w - s) // 2, (h - s) // 2
        img = img.crop((x, y, x + s, y + s))
        arr = np.asarray(img)
        if self.train and rng.random() < 0.5:
            arr = arr[:, ::-1].copy()
        return arr

    def __getitem__(self, idx):
        # train: lấy seed từ RNG của torch (DataLoader seed từng worker theo torch.manual_seed)
        #        -> tái lập được theo seed của run; eval: cố định theo idx
        if self.train:
            rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))
        else:
            rng = np.random.default_rng((self.seed, idx))
        rgb = self._load(idx, rng)
        L, ab = rgb_to_lab(rgb)
        L_in = L
        if self.degrade_p > 0 and rng.random() < self.degrade_p:
            gray01 = (L[0] + 1.0) * L_SCALE / 100.0
            deg, _ = self.degrader(gray01, rng)
            L_in = (deg * 100.0 / L_SCALE - 1.0)[None].astype(np.float32)
        out = {
            "L": torch.from_numpy(L),
            "L_in": torch.from_numpy(np.ascontiguousarray(L_in)),
            "ab": torch.from_numpy(ab),
            "path": self.files[idx],
        }
        if self.hints is not None:
            from .hints import rasterize, sample_k_train, sample_points

            k = sample_k_train(rng, **self.hints) if self.train else 0
            out["hint"] = torch.from_numpy(rasterize(sample_points(ab, k, rng), *ab.shape[1:]))
        return out


class MixSampler(torch.utils.data.Sampler):
    """Trộn tập chính (dùng hết mỗi epoch) với tập phụ lớn (rút ngẫu nhiên mỗi epoch).

    Dùng với ConcatDataset([main, mix]): chỉ số < n_main là tập chính, còn lại là tập phụ.
    `frac` = tỉ lệ ảnh tập phụ trong một epoch (vd 0.5 → mỗi batch ~ nửa COCO, giảm quên – 0011).
    """

    def __init__(self, n_main: int, n_mix: int, frac: float, generator: torch.Generator | None = None):
        assert 0.0 <= frac < 1.0
        self.n_main, self.n_mix, self.generator = n_main, n_mix, generator
        self.k = min(n_mix, round(n_main * frac / (1.0 - frac)))

    def __len__(self):
        return self.n_main + self.k

    def __iter__(self):
        mix = torch.randperm(self.n_mix, generator=self.generator)[: self.k] + self.n_main
        idx = torch.cat([torch.arange(self.n_main), mix])
        return iter(idx[torch.randperm(len(idx), generator=self.generator)].tolist())
