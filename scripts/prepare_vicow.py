"""Tiền xử lý ViCoW và chia tập THEO PHIM (leave-one-film-out).

Cấu trúc nguồn (Kaggle `rhythmgc/vietnamfilmframe`):
    <root>/Color_image/VIDEO{1..4}_<TênPhim>/frame_XXXX.jpg

Đầu ra:
    <out>/vicow/<film>/frame_XXXX.jpg      resize cạnh ngắn 256 (giữ 16:9), JPEG q95 4:4:4
    <out>/splits/vicow_<film>.txt          danh sách frame của từng phim
    <out>/splits/vicow_folds.json          fold k: test = phim k, train/val = 3 phim còn lại
                                           (val = 10% frame của các phim train, theo seed)

Không dùng split ngẫu nhiên chính thức của ViCoW vì frame cùng cảnh rơi vào cả
train và test (rò rỉ) – xem specs/decisions/0001.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vicow-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-per-film", type=int, default=None, help="chỉ để debug local")
    a = ap.parse_args()

    color_dir = a.vicow_root / "Color_image"
    films = sorted(d for d in color_dir.iterdir() if d.is_dir())
    if not films:
        sys.exit(f"Không thấy thư mục phim trong {color_dir}")
    splits = a.out / "splits"
    splits.mkdir(parents=True, exist_ok=True)

    per_film, stats = {}, Counter()
    with ProcessPoolExecutor(a.workers) as ex:
        for fd in films:
            film = fd.name.split("_", 1)[0].lower()  # video1..video4
            srcs = sorted(fd.glob("*.jpg"))[: a.limit_per_film]
            dsts = [a.out / "vicow" / film / s.name for s in srcs]
            # skip_gray=False: frame phim thời chiến có thể có cảnh gần đơn sắc, vẫn giữ
            res = list(ex.map(process_one, srcs, dsts, [a.size] * len(srcs),
                              [False] * len(srcs), [False] * len(srcs)))
            ok = [f"vicow/{film}/{d.name}" for d, r in zip(dsts, res) if r == "ok"]
            for r in res:
                stats[r.split(":")[0]] += 1
            per_film[film] = {"name": fd.name, "files": ok}
            (splits / f"vicow_{film}.txt").write_text("\n".join(ok) + "\n")
            print(f"  {fd.name}: {len(ok)} frame", flush=True)

    folds = []
    names = sorted(per_film)
    for k, test_film in enumerate(names):
        train_pool = [f for n in names if n != test_film for f in per_film[n]["files"]]
        rnd = random.Random(a.seed + k)
        rnd.shuffle(train_pool)
        n_val = int(len(train_pool) * a.val_frac)
        folds.append({
            "fold": k,
            "test_film": test_film,
            "test_film_name": per_film[test_film]["name"],
            "train": sorted(train_pool[n_val:]),
            "val": sorted(train_pool[:n_val]),
            "test": per_film[test_film]["files"],
        })
    (splits / "vicow_folds.json").write_text(json.dumps(folds, indent=1, ensure_ascii=False))
    summary = {
        "films": {n: {"name": per_film[n]["name"], "frames": len(per_film[n]["files"])} for n in names},
        "folds": [{"fold": f["fold"], "test_film": f["test_film"], "train": len(f["train"]),
                   "val": len(f["val"]), "test": len(f["test"])} for f in folds],
        "stats": dict(stats),
        "seed": a.seed,
    }
    (splits / "vicow_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
