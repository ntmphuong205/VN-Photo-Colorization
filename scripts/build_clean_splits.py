"""Sinh danh sách split VN sạch từ `vn_meta.csv` và `quan_phuc_labels_v2.csv`.

    python scripts/build_clean_splits.py \
        --meta outputs/prepare_vn_v2/data/splits/vn_meta.csv \
        --labels data/labels/quan_phuc_labels_v2.csv \
        --out outputs/prepare_vn_v2/data/splits
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vnc.labels import build_vn_clean_splits  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True, type=Path, help="Đường dẫn vn_meta.csv")
    ap.add_argument("--labels", required=True, type=Path, help="Đường dẫn quan_phuc_labels_v2.csv")
    ap.add_argument("--out", required=True, type=Path, help="Thư mục ghi các file split .txt")
    a = ap.parse_args()
    counts = build_vn_clean_splits(a.meta, a.labels, a.out)
    print(json.dumps(counts, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
