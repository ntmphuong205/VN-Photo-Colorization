# Thân kernel "vnc-prepare-vn" (CPU). Xử lý ảnh màu VN do nhóm thu thập (decision 0010).
# Đầu ra: /kaggle/working/data/{vn/, splits/vn_*} -> gắn làm input cho kernel fine-tune.
import os
import subprocess
import sys
from glob import glob
from pathlib import Path

CODE = Path("/kaggle/working/code")
OUT = Path("/kaggle/working/data")
WORKERS = str(os.cpu_count() or 4)


def sh(*args):
    print("+", " ".join(map(str, args)), flush=True)
    subprocess.run([sys.executable, *map(str, args)], check=True)


hits = sorted(glob("/kaggle/input/**/manifest_all.csv", recursive=True))
if not hits:
    sys.exit("Không tìm thấy manifest_all.csv")
vn_root = Path(hits[0]).parent
print("VN root:", vn_root, flush=True)

sh(CODE / "scripts/prepare_vn.py", "--vn-root", vn_root, "--out", OUT, "--workers", WORKERS)
# Tập test xuống cấp cố định (cho stage R / bảng 2×2), giống COCO và ViCoW
sh(CODE / "scripts/make_degraded_testset.py", "--root", OUT, "--out", OUT,
   "--list", OUT / "splits/vn_test.txt")

subprocess.run(["rm", "-rf", str(CODE)])
total = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
print(f"Xong. Tổng dung lượng: {total / 1e9:.2f} GB")
