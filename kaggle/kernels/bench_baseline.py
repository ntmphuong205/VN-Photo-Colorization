# Thân kernel "vnc-bench-baseline" (GPU T4, cần Internet để tải DDColor + trọng số).
# 1) đo VRAM fine-tune DDColor-tiny  2) benchmark gray / DDColor-tiny / DDColor-large
# trên COCO test và 4 phim ViCoW, đầu vào sạch + xuống cấp. Output: ít file (JSON + ảnh mẫu).
import os
import subprocess
import sys
from glob import glob
from pathlib import Path

CODE = Path("/kaggle/working/code")
OUT = Path("/kaggle/working/out")


def run(cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True, **kw)


run([sys.executable, "-m", "pip", "install", "-q", "lpips", "kornia", "torch-fidelity",
     "torchmetrics", "huggingface_hub"])
run(["git", "clone", "-q", "--depth", "1", "https://github.com/piddnad/DDColor",
     CODE / "third_party/DDColor"])

hits = sorted(glob("/kaggle/input/**/splits/coco_report.json", recursive=True))
data = Path(hits[0]).parents[1]
print("Data root:", data, flush=True)

env = {**os.environ, "PYTHONWARNINGS": "ignore"}
run([sys.executable, CODE / "scripts/probe_vram.py", "--out", OUT / "vram_ddcolor_tiny.json"], env=env)
run([sys.executable, CODE / "scripts/run_benchmark.py", "--root", data,
     "--models", "gray", "ddcolor_paper_tiny", "ddcolor_paper",
     "--sets", "coco_test", "vicow_video1", "vicow_video2", "vicow_video3", "vicow_video4",
     "--out", OUT, "--n-samples", 4], env=env)
subprocess.run(["rm", "-rf", str(CODE)])
print("Xong")
