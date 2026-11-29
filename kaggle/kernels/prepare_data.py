# Thân kernel "vnc-prepare-data" (CPU). Chạy sau phần header do build_kernel.py thêm vào.
# Đầu ra: /kaggle/working/data  -> gắn làm input cho notebook train (Add input -> Notebook output).
import os
import subprocess
import sys
from glob import glob
from pathlib import Path

CODE = Path("/kaggle/working/code")
OUT = Path("/kaggle/working/data")
WORKERS = str(os.cpu_count() or 4)


def find_one(pattern: str) -> Path:
    hits = sorted(glob(pattern, recursive=True))
    if not hits:
        sys.exit(f"Không tìm thấy: {pattern}")
    return Path(hits[0])


def sh(*args):
    print("+", " ".join(map(str, args)), flush=True)
    subprocess.run([sys.executable, *map(str, args)], check=True)


# Đường dẫn mount có thể khác nhau giữa các phiên bản Kaggle -> dò tự động
coco_root = find_one("/kaggle/input/**/coco2017/train2017").parent
vicow_root = find_one("/kaggle/input/**/Color_image").parent
print("COCO:", coco_root, "| ViCoW:", vicow_root)

sh(CODE / "scripts/prepare_coco.py", "--coco-root", coco_root, "--out", OUT,
   "--n-train", 20000, "--workers", WORKERS)
sh(CODE / "scripts/prepare_vicow.py", "--vicow-root", vicow_root, "--out", OUT,
   "--workers", WORKERS)
vicow_lists = sorted((OUT / "splits").glob("vicow_video*.txt"))
sh(CODE / "scripts/make_degraded_testset.py", "--root", OUT, "--out", OUT,
   "--list", OUT / "splits/coco_test.txt", *vicow_lists)

# Xoá code giải nén để output gọn
subprocess.run(["rm", "-rf", str(CODE)])
total = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
print(f"Xong. Tổng dung lượng: {total / 1e9:.2f} GB")
