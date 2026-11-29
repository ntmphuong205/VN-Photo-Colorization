# Thân kernel train pix2pix (GPU T4). build_kernel.py thay __RUNS__ và __BENCH__ khi đóng gói.
#   RUNS : danh sách run, chạy tuần tự trong cùng phiên
#   BENCH: True -> sau khi train, chấm G_final trên COCO test + 4 phim ViCoW (sạch + xuống cấp)
# Output: /kaggle/working/runs/<name>/{G_final.pt, ckpt_last.pt, log.jsonl, samples/}, bench/results.json
import json
import subprocess
import sys
from glob import glob
from pathlib import Path

RUNS = __RUNS__
BENCH = __BENCH__
TIME_BUDGET_H = 11.0  # tổng cho cả phiên (Kaggle giới hạn 12 giờ)

CODE = Path("/kaggle/working/code")
OUT = Path("/kaggle/working")


def run(cmd):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True)


data = Path(sorted(glob("/kaggle/input/**/splits/coco_report.json", recursive=True))[0]).parents[1]
print("Data root:", data, flush=True)

import time  # noqa: E402

t0 = time.time()
for r in RUNS:
    left = TIME_BUDGET_H - (time.time() - t0) / 3600 - (0.5 if BENCH else 0.1)
    if left <= 0.2:
        print("Hết thời gian, bỏ qua", r["name"], flush=True)
        continue
    run([sys.executable, CODE / "scripts/train_pix2pix.py", "--config", CODE / r["config"],
         "--out", OUT / "runs" / r["name"], "--data-root", data, "--seed", r["seed"],
         "--time-budget-h", round(left, 2), *r.get("extra", [])])

if BENCH:
    run([sys.executable, "-m", "pip", "install", "-q", "lpips", "torch-fidelity", "torchmetrics"])
    models = [f"{r['name']}=pix2pix:{OUT / 'runs' / r['name'] / 'G_final.pt'}" for r in RUNS
              if (OUT / "runs" / r["name"] / "G_final.pt").exists()]
    run([sys.executable, CODE / "scripts/run_benchmark.py", "--root", data, "--models", *models,
         "--sets", "coco_test", "vicow_video1", "vicow_video2", "vicow_video3", "vicow_video4",
         "--out", OUT / "bench", "--n-samples", 4])

subprocess.run(["rm", "-rf", str(CODE)])
print(json.dumps({"done": True, "hours": round((time.time() - t0) / 3600, 2)}))
