"""Lọc và sinh danh sách split sạch cho dữ liệu VN từ `vn_meta.csv` và `quan_phuc_labels_v2.csv`.

Dùng được cả ở máy cục bộ (`scripts/build_clean_splits.py`) và bên trong Kaggle kernel
(nhúng qua `kaggle/build_kernel.py`), không cần chạy lại `vnc-prepare-vn`.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

EXCLUDE_TRAIN_LABELS = frozenset({"khong_phai", "nuoc_ngoai"})
# Token khớp chính xác (tránh 'trung' khớp nhầm 'viet_trung' / 'trung_quoc')
BAD_EXACT_TOKENS = frozenset({"trung", "vien_trang_hai_ben", "anh_ghep_4_khung", "do_hoa_minh_hoa"})
# Chuỗi con khớp cả tag ghép (vd 'watermark_lon', 'cong_an_xanh_watermark', 'cong_an_xoay_90_do')
BAD_SUBSTRINGS = ("watermark", "xoay_90_do")
TINY_EXACT_TOKENS = frozenset({"chu_the_qua_nho"})


def _parse_tokens(ghi_chu: str) -> list[str]:
    if not ghi_chu:
        return []
    return [t.strip() for t in ghi_chu.replace(";", ",").split(",") if t.strip()]


def has_bad_tag(ghi_chu: str, include_tiny: bool = False) -> bool:
    tokens = _parse_tokens(ghi_chu)
    if any(t in BAD_EXACT_TOKENS for t in tokens):
        return True
    if any(sub in t for t in tokens for sub in BAD_SUBSTRINGS):
        return True
    if include_tiny and any(t in TINY_EXACT_TOKENS for t in tokens):
        return True
    return False


def load_uniform_labels(labels_csv: str | Path) -> dict[str, dict[str, str]]:
    with open(labels_csv, encoding="utf-8") as f:
        return {r["file"]: r for r in csv.DictReader(f)}


def _write_list(path: Path, items: list[str]) -> int:
    uniq = sorted(items)
    path.write_text("\n".join(uniq) + ("\n" if uniq else ""), encoding="utf-8")
    return len(uniq)


def build_vn_clean_splits(
    meta_csv: str | Path,
    labels_csv: str | Path | None,
    out_dir: str | Path,
) -> dict[str, int]:
    """Sinh các split sạch từ `vn_meta.csv` (và `quan_phuc_labels_v2.csv` nếu có).

    Luôn tạo thêm `vn_train_<category>.txt` (tương thích ngược với config cũ).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(meta_csv, encoding="utf-8") as f:
        meta = list(csv.DictReader(f))

    by_cat_train: dict[str, list[str]] = defaultdict(list)
    for r in meta:
        if r["split"] == "train":
            by_cat_train[r["category"]].append(r["path"])

    counts: dict[str, int] = {}
    for cat, paths in sorted(by_cat_train.items()):
        counts[f"vn_train_{cat}"] = _write_list(out / f"vn_train_{cat}.txt", paths)

    if labels_csv is None or not Path(labels_csv).exists():
        return counts

    labels = load_uniform_labels(labels_csv)
    lists: dict[str, list[str]] = {
        "vn_train_clean": [],
        "vn_train_quan_phuc_clean": [],
        "vn_train_bodoi_oliu": [],
        "vn_train_quan_phuc_xanh": [],
        "vn_val_clean": [],
        "vn_val_bodoi_oliu": [],
        "vn_test_clean": [],
        "vn_test_quan_phuc_clean": [],
        "vn_test_bodoi_oliu": [],
        "vn_test_ranri": [],
        "vn_test_haiquan_trang": [],
    }
    dropped = defaultdict(int)
    unmatched_qp = 0

    for r in meta:
        sp, cat, path = r["split"], r["category"], r["path"]
        if cat != "quan_phuc":
            if sp == "train":
                lists["vn_train_clean"].append(path)
            elif sp == "val":
                lists["vn_val_clean"].append(path)
            elif sp == "test":
                lists["vn_test_clean"].append(path)
            continue

        lr = labels.get(r["file"])
        if lr is None:
            unmatched_qp += 1
            continue
        nhan = lr["nhan"].strip()
        ghi_chu = lr.get("ghi_chu", "")
        is_excluded = nhan in EXCLUDE_TRAIN_LABELS
        is_bad = has_bad_tag(ghi_chu, include_tiny=False)
        is_bad_or_tiny = has_bad_tag(ghi_chu, include_tiny=True)

        if sp == "train":
            if is_excluded:
                dropped[f"train_{nhan}"] += 1
                continue
            if is_bad:
                dropped["train_bad_tag"] += 1
                continue
            lists["vn_train_clean"].append(path)
            lists["vn_train_quan_phuc_clean"].append(path)
            if not is_bad_or_tiny:
                if nhan == "bodoi_oliu":
                    lists["vn_train_bodoi_oliu"].append(path)
                if nhan in ("bodoi_oliu", "ranri"):
                    lists["vn_train_quan_phuc_xanh"].append(path)
        elif sp == "val":
            if is_excluded or is_bad:
                dropped["val_filtered"] += 1
                continue
            lists["vn_val_clean"].append(path)
            if nhan == "bodoi_oliu" and not is_bad_or_tiny:
                lists["vn_val_bodoi_oliu"].append(path)
        elif sp == "test":
            if is_excluded:
                dropped[f"test_{nhan}"] += 1
                continue
            lists["vn_test_clean"].append(path)
            lists["vn_test_quan_phuc_clean"].append(path)
            if nhan == "bodoi_oliu":
                lists["vn_test_bodoi_oliu"].append(path)
            elif nhan == "ranri":
                lists["vn_test_ranri"].append(path)
            elif nhan == "haiquan_trang":
                lists["vn_test_haiquan_trang"].append(path)

    for name, paths in lists.items():
        counts[name] = _write_list(out / f"{name}.txt", paths)

    summary = {
        "counts": counts,
        "dropped": dict(sorted(dropped.items())),
        "unmatched_quan_phuc": unmatched_qp,
    }
    (out / "vn_clean_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return counts
