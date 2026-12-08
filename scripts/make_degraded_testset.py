"""Sinh tập test xuống cấp CỐ ĐỊNH (chạy một lần, lưu ra đĩa).

Với mỗi ảnh màu sạch trong danh sách:
    - lấy kênh L, áp Degrader (kiểu train + kiểu holdout) với seed riêng theo tên file
    - lưu ảnh xám hỏng PNG 8-bit cùng đường dẫn tương đối dưới <out>/degraded/
    - ghi manifest JSON: file -> các bước hư hỏng đã áp dụng

Ảnh màu gốc vẫn là ground truth để tính metric.

    python scripts/make_degraded_testset.py --root data --list data/splits/coco_test.txt --out data
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vnc import SEED  # noqa: E402
from vnc.color import rgb_to_gray_L  # noqa: E402
from vnc.datasets import read_list  # noqa: E402
from vnc.degrade import seed_for, make_print_degrader, make_test_degrader  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path, help="thư mục chứa ảnh sạch")
    ap.add_argument("--list", required=True, type=Path, nargs="+")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--kinds", choices=["test", "print_v2"], default="test",
                    help="test: kiểu train v1 + holdout; print_v2: ảnh chụp lại bản in (vân giấy/halftone/watermark)")
    a = ap.parse_args()

    deg = make_test_degrader() if a.kinds == "test" else make_print_degrader()
    for lst in a.list:
        manifest = {}
        files = read_list(lst)
        for i, f in enumerate(files):
            rgb = np.asarray(Image.open(a.root / f).convert("RGB"))
            gray = rgb_to_gray_L(rgb)
            rng = np.random.default_rng(seed_for(f, a.seed))
            out, kinds = deg(gray, rng)
            rel = Path("degraded") / Path(f).with_suffix(".png")
            dst = a.out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray((out * 255 + 0.5).astype(np.uint8)).save(dst)
            manifest[f] = {"degraded": str(rel), "ops": kinds}
            if (i + 1) % 500 == 0:
                print(f"  {lst.name}: {i + 1}/{len(files)}", flush=True)
        mpath = a.out / "splits" / f"{lst.stem}_degraded.json"
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(manifest, indent=1))
        print(f"{lst.name}: {len(files)} ảnh -> {mpath}")


if __name__ == "__main__":
    main()
