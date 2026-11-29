"""Chọn và tiền xử lý tập con COCO 2017.

- train: chọn ngẫu nhiên (seed cố định) N ảnh từ train2017, bỏ ảnh vốn đã xám.
- test : toàn bộ val2017 (bỏ ảnh xám).
- resize cạnh ngắn 256 + center-crop 256×256, lưu JPEG q95 4:4:4.

Ví dụ (Kaggle):
    python scripts/prepare_coco.py \
        --coco-root /kaggle/input/coco-2017-dataset/coco2017 \
        --out /kaggle/working/data --n-train 20000
Ví dụ (local, coco128):
    python scripts/prepare_coco.py --coco-root data/raw/coco128/images \
        --train-dir train2017 --val-dir train2017 --n-train 100 --n-val 28 --out data/sample
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vnc import SEED  # noqa: E402
from vnc.prep import process_one  # noqa: E402


def run(files, src_dir, out_dir, rel_prefix, want, size, workers):
    """Xử lý theo thứ tự cho tới khi đủ `want` ảnh hợp lệ (want=None: tất cả)."""
    kept, stats = [], Counter()
    with ProcessPoolExecutor(workers) as ex:
        i = 0
        chunk = max(workers * 32, 256)
        while i < len(files) and (want is None or len(kept) < want):
            batch = files[i:i + chunk]
            i += chunk
            dsts = [out_dir / rel_prefix / (Path(f).stem + ".jpg") for f in batch]
            res = ex.map(process_one, [src_dir / f for f in batch], dsts,
                         [size] * len(batch), [True] * len(batch))
            for f, d, r in zip(batch, dsts, res):
                stats[r.split(":")[0]] += 1
                if r == "ok":
                    if want is not None and len(kept) >= want:
                        d.unlink(missing_ok=True)
                        continue
                    kept.append(f"{rel_prefix}/{d.name}")
            print(f"  {rel_prefix}: {len(kept)} ảnh hợp lệ / đã duyệt {min(i, len(files))}", flush=True)
    return kept, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco-root", required=True, type=Path)
    ap.add_argument("--train-dir", default="train2017")
    ap.add_argument("--val-dir", default="val2017")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-val", type=int, default=None, help="mặc định: toàn bộ val")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    splits = a.out / "splits"
    splits.mkdir(parents=True, exist_ok=True)
    report = {}

    tr_src = a.coco_root / a.train_dir
    tr_files = sorted(p.name for p in tr_src.glob("*.jpg"))
    random.Random(a.seed).shuffle(tr_files)
    va_src = a.coco_root / a.val_dir
    va_files = sorted(p.name for p in va_src.glob("*.jpg"))
    if a.train_dir == a.val_dir:  # chế độ sample: tách đôi cùng thư mục
        va_files = tr_files[a.n_train:]
        tr_files = tr_files[:a.n_train]

    print(f"COCO train: {len(tr_files)} file nguồn, val: {len(va_files)} file nguồn")
    tr, s1 = run(tr_files, tr_src, a.out, "coco/train", a.n_train, a.size, a.workers)
    va, s2 = run(va_files, va_src, a.out, "coco/test", a.n_val, a.size, a.workers)
    (splits / "coco_train.txt").write_text("\n".join(tr) + "\n")
    (splits / "coco_test.txt").write_text("\n".join(va) + "\n")
    report = {"train": {"kept": len(tr), **s1}, "test": {"kept": len(va), **s2}, "seed": a.seed}
    (splits / "coco_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
