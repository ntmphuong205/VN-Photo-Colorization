# Thân kernel fine-tune VN (GPU T4, decision 0008). build_kernel.py thay __INIT_RUN__, __CONFIG__, __FOLDS__, __TAG__.
#   Mỗi fold k: khởi tạo từ checkpoint của run __INIT_RUN__ (output kernel nguồn), train trên 3 phim còn lại,
#   chấm trên phim bị giữ ra (sạch + xuống cấp) và trên COCO test (đo mức "quên" kiến thức COCO).
# Output: /kaggle/working/runs/<tag>_f<k>/{G_best.pt, G_final.pt, log.jsonl, samples/}, bench/<...>/results.json
import json
import subprocess
import sys
import time
from glob import glob
from pathlib import Path

INIT_RUN = __INIT_RUN__
CONFIG = __CONFIG__
FOLDS = __FOLDS__
TAG = __TAG__
TIME_BUDGET_H = 11.0

CODE = Path("/kaggle/working/code")
OUT = Path("/kaggle/working")


def run(cmd):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True)


data = Path(sorted(glob("/kaggle/input/**/splits/coco_report.json", recursive=True))[0]).parents[1]
init = sorted(glob(f"/kaggle/input/**/runs/{INIT_RUN}/ckpt_last.pt", recursive=True)) \
    or sorted(glob(f"/kaggle/input/**/runs/{INIT_RUN}/G_final.pt", recursive=True))
assert init, f"không thấy checkpoint của {INIT_RUN}"
init = init[0]
print("Data root:", data, "| init:", init, flush=True)
folds = json.loads((data / "splits/vicow_folds.json").read_text())

t0 = time.time()
for i, k in enumerate(FOLDS):
    left = TIME_BUDGET_H - (time.time() - t0) / 3600 - 0.8  # chừa thời gian chấm điểm
    per = left / (len(FOLDS) - i)
    if per <= 0.2:
        print("Hết thời gian, bỏ fold", k, flush=True)
        continue
    run([sys.executable, CODE / "scripts/train_pix2pix.py", "--config", CODE / CONFIG,
         "--out", OUT / "runs" / f"{TAG}_f{k}", "--data-root", data, "--fold", k, "--init", init,
         "--time-budget-h", round(per, 2)])

run([sys.executable, "-m", "pip", "install", "-q", "lpips", "torch-fidelity", "torchmetrics"])
coco_models = []
for k in FOLDS:
    d = OUT / "runs" / f"{TAG}_f{k}"
    if not (d / "G_best.pt").exists():
        continue
    film = folds[k]["test_film"]
    run([sys.executable, CODE / "scripts/run_benchmark.py", "--root", data,
         "--models", f"{TAG}_f{k}_best=pix2pix:{d / 'G_best.pt'}", f"{TAG}_f{k}_final=pix2pix:{d / 'G_final.pt'}",
         "--sets", f"vicow_{film}", "--out", OUT / "bench" / f"fold{k}", "--n-samples", 8])
    coco_models.append(f"{TAG}_f{k}_best=pix2pix:{d / 'G_best.pt'}")
if coco_models:
    run([sys.executable, CODE / "scripts/run_benchmark.py", "--root", data, "--models", *coco_models,
         "--sets", "coco_test", "--inputs", "clean", "--out", OUT / "bench" / "coco", "--n-samples", 4])

merged = {}
for f in sorted((OUT / "bench").glob("*/results.json")):
    merged.update(json.loads(f.read_text()))
(OUT / "bench" / "results.json").write_text(json.dumps(merged, indent=1))
subprocess.run(["rm", "-rf", str(CODE)])
print(json.dumps({"done": True, "hours": round((time.time() - t0) / 3600, 2)}))
