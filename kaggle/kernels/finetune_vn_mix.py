# Thân kernel A2-VN v2 (GPU T4, decision 0011). build_kernel.py thay __INIT_RUN__, __CONFIG__, __FOLDS__, __TAG__,
# __PREV_TAG__.
#   Mỗi fold k: khởi tạo từ A2 (__INIT_RUN__), train trên ViCoW 3 phim còn lại + ảnh VN nhóm thu thập (vn_train),
#   trộn COCO mỗi epoch. Chấm:
#     - phim bị giữ ra (sạch + xuống cấp)               -> so trực tiếp với A2-VN v1 (__PREV_TAG__)
#     - vn_test theo category (sạch)                    -> "màu đồ vật/quân phục VN"; so với A2, v1, ảnh xám
#     - COCO test (sạch)                                -> mức quên
# Dữ liệu: gộp vnc-prepare-data + vnc-prepare-vn thành một root bằng symlink ở /tmp (không phình output).
# Output: /kaggle/working/runs/<tag>_f<k>/{G_best.pt, G_final.pt, log.jsonl, samples/}, bench/<...>/results.json
import json
import os
import subprocess
import sys
import time
from glob import glob
from pathlib import Path

INIT_RUN = __INIT_RUN__
CONFIG = __CONFIG__
FOLDS = __FOLDS__
TAG = __TAG__
PREV_TAG = __PREV_TAG__
TIME_BUDGET_H = 11.0
VN_CATS = ["quan_phuc", "do_vat_xua", "trang_phuc", "nong_thon", "pho_kien_truc", "con_nguoi", "co_bieu_tuong"]

CODE = Path("/kaggle/working/code")
OUT = Path("/kaggle/working")
DATA = Path("/tmp/dataroot")


def run(cmd):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True)


def merge_into(dst: Path, src: Path):
    """Symlink nội dung src vào dst; thư mục trùng tên ở cả hai nguồn thì tạo thật rồi gộp đệ quy."""
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        q = dst / p.name
        if q.is_symlink() and p.is_dir() and q.resolve().is_dir():
            old = q.resolve()
            q.unlink()
            merge_into(q, old)
            merge_into(q, p)
        elif q.is_dir() and p.is_dir():
            merge_into(q, p)
        elif not q.exists():
            os.symlink(p, q)
        else:
            sys.exit(f"Trùng file khi gộp dữ liệu: {q}")


def find_root(marker):
    hits = sorted(glob(f"/kaggle/input/**/splits/{marker}", recursive=True))
    assert hits, f"không thấy {marker}"
    return Path(hits[0]).parents[1]


base, vn = find_root("coco_report.json"), find_root("vn_report.json")
merge_into(DATA, base)
merge_into(DATA, vn)
print("Data:", base, "+", vn, "->", DATA, flush=True)


def ckpt(run_name, names):
    for n in names:
        hits = sorted(glob(f"/kaggle/input/**/runs/{run_name}/{n}", recursive=True))
        if hits:
            return hits[0]
    return None


init = ckpt(INIT_RUN, ["ckpt_last.pt", "G_final.pt"])
assert init, f"không thấy checkpoint của {INIT_RUN}"
print("Init:", init, flush=True)
folds = json.loads((DATA / "splits/vicow_folds.json").read_text())

t0 = time.time()
for i, k in enumerate(FOLDS):
    left = TIME_BUDGET_H - (time.time() - t0) / 3600 - 1.0  # chừa thời gian chấm điểm
    per = left / (len(FOLDS) - i)
    if per <= 0.2:
        print("Hết thời gian, bỏ fold", k, flush=True)
        continue
    run([sys.executable, CODE / "scripts/train_pix2pix.py", "--config", CODE / CONFIG,
         "--out", OUT / "runs" / f"{TAG}_f{k}", "--data-root", DATA, "--fold", k, "--init", init,
         "--time-budget-h", round(per, 2)])

run([sys.executable, "-m", "pip", "install", "-q", "lpips", "torch-fidelity", "torchmetrics"])
bench = [sys.executable, CODE / "scripts/run_benchmark.py", "--root", DATA]
new_models, vn_models = [], ["gray"]
a2 = ckpt(INIT_RUN, ["G_final.pt"])
if a2:
    vn_models.append(f"a2=pix2pix:{a2}")
for k in FOLDS:
    d = OUT / "runs" / f"{TAG}_f{k}"
    if not (d / "G_best.pt").exists():
        continue
    film = folds[k]["test_film"]
    models = [f"{TAG}_f{k}_best=pix2pix:{d / 'G_best.pt'}", f"{TAG}_f{k}_final=pix2pix:{d / 'G_final.pt'}"]
    prev = ckpt(f"{PREV_TAG}_f{k}", ["G_best.pt"])
    if prev:  # v1 chấm lại cùng lúc để so cùng điều kiện
        vn_models.append(f"{PREV_TAG}_f{k}_best=pix2pix:{prev}")
    run([*bench, "--models", *models, "--sets", f"vicow_{film}", "--out", OUT / "bench" / f"fold{k}",
         "--n-samples", 8])
    new_models.append(models[0])
if new_models:
    run([*bench, "--models", *vn_models, *new_models, "--sets", "vn_test", *[f"vn_test_{c}" for c in VN_CATS],
         "--inputs", "clean", "--no-fid", "--out", OUT / "bench" / "vn", "--n-samples", 6])
    run([*bench, "--models", *new_models, "--sets", "coco_test", "--inputs", "clean",
         "--out", OUT / "bench" / "coco", "--n-samples", 4])

merged = {}
for f in sorted((OUT / "bench").glob("*/results.json")):
    merged.update(json.loads(f.read_text()))
(OUT / "bench" / "results.json").write_text(json.dumps(merged, indent=1))
subprocess.run(["rm", "-rf", str(CODE)])
print(json.dumps({"done": True, "hours": round((time.time() - t0) / 3600, 2)}))
