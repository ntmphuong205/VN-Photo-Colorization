"""Tiền xử lý ảnh màu Việt Nam do nhóm thu thập (Kaggle `hienminhpham/vnc-vn-color-raw`).

Nguồn:
    <root>/manifest_all.csv     member,file,category,source_url,license,author,group,year,note,split
    <root>/<member>/<category>/<file>   (tên file có thể mang tiền tố member khác, nên dò theo tên)

Đầu ra:
    <out>/vn/<category>/<stem>.jpg   resize cạnh ngắn 256 (giữ tỉ lệ), JPEG q95 4:4:4
    <out>/splits/vn_{train,val,test}.txt
    <out>/splits/vn_test_<category>.txt     để chấm riêng từng nhóm (vd quan_phuc)
    <out>/splits/vn_meta.csv                file đã xử lý + category, group, license, press, split
    <out>/splits/vn_report.json

Chia theo GROUP (ảnh cùng buổi chụp/nguồn chung một tập, tránh gần-trùng rò rỉ), cân đối theo category.
Dòng có split=train trong manifest bị ép vào train. Ảnh `press-copyright` chỉ dùng nội bộ (decision 0010).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vnc import SEED  # noqa: E402
from vnc.prep import group_split, process_one  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vn-root", required=True, type=Path, help="thư mục chứa manifest_all.csv")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="chỉ để debug local")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.vn_root / "manifest_all.csv", encoding="utf-8")))
    index = {p.name: p for p in a.vn_root.rglob("*") if p.suffix.lower() in IMG_EXT}
    missing = [r["file"] for r in rows if r["file"] not in index]
    rows = [r for r in rows if r["file"] in index]
    if a.limit:
        rows = rows[: a.limit]
    print(f"manifest: {len(rows)} ảnh có file, thiếu file: {len(missing)}", flush=True)

    # Chia trên toàn bộ manifest (trước khi lọc lỗi) để split không phụ thuộc kết quả xử lý ảnh
    forced = {r["group"]: "train" for r in rows if r.get("split", "").strip().lower() == "train"}
    assign = group_split(rows, {"test": a.test_frac, "val": a.val_frac}, a.seed, forced=forced)

    srcs = [index[r["file"]] for r in rows]
    rels = [f"vn/{r['category']}/{Path(r['file']).stem}.jpg" for r in rows]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(process_one, srcs, [a.out / x for x in rels], [a.size] * len(rows),
                          [False] * len(rows), [True] * len(rows), chunksize=8))

    stats = Counter(x.split(":")[0] for x in res)
    errors = [(r["file"], x) for r, x in zip(rows, res) if x != "ok"]
    splits_dir = a.out / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    lists = defaultdict(list)
    table = Counter()
    with open(splits_dir / "vn_meta.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "file", "category", "group", "license", "press", "year", "split", "uniform_origin"])
        for r, rel, x in zip(rows, rels, res):
            if x != "ok":
                continue
            sp = assign[r["group"]]
            press = int(r["license"].strip().lower() in ("press-copyright", "unknown-web"))
            w.writerow([rel, r["file"], r["category"], r["group"], r["license"], press, r["year"], sp,
                        r.get("uniform_origin", "")])
            lists[sp].append(rel)
            if sp == "test":
                lists[f"test_{r['category']}"].append(rel)
            table[(sp, r["category"])] += 1
    for name, files in lists.items():
        (splits_dir / f"vn_{name}.txt").write_text("\n".join(sorted(files)) + "\n")

    groups = defaultdict(set)
    for r in rows:
        groups[assign[r["group"]]].add(r["group"])
    cats = sorted({c for _, c in table})
    report = {
        "seed": a.seed,
        "stats": dict(stats),
        "missing_files": missing,
        "errors": errors,
        "split_images": {s: len(lists[s]) for s in ("train", "val", "test")},
        "split_groups": {s: len(groups[s]) for s in ("train", "val", "test")},
        "by_category": {c: {s: table[(s, c)] for s in ("train", "val", "test")} for c in cats},
    }
    (splits_dir / "vn_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in report.items() if k != "missing_files"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
