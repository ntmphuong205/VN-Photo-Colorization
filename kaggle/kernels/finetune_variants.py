# Thân kernel so sánh nhiều biến thể fine-tune trên ít fold (GPU T4, decision 0012).
# build_kernel.py thay __INIT_RUN__, __VARIANTS__ [{tag, config}], __FOLDS__, __BASELINES__ [{label, run, file}].
#   Mỗi biến thể × fold: khởi tạo từ A2, train (ViCoW fold + vn_train + trộn COCO theo config).
#   Chấm (đầu vào sạch): phim bị giữ ra, vn_test theo category (có hue_acc/green_acc), COCO test (FID).
#   Baseline (vd v2 cùng fold, A2) chấm lại cùng lúc để có metric mới, cùng điều kiện.
# Dữ liệu: gộp vnc-prepare-data + vnc-prepare-vn bằng symlink ở /tmp.
import json
import os
import subprocess
import sys
import time
from glob import glob
from pathlib import Path

INIT_RUN = __INIT_RUN__
INIT_FILES = __INIT_FILES__
VARIANTS = __VARIANTS__
FOLDS = __FOLDS__
BASELINES = __BASELINES__
BENCH_ARGS = __BENCH_ARGS__      # vd ["--resize", "keep", "--short", 286] (0013)
HINT_BENCH = __HINT_BENCH__      # [{"hints": k, "mode": "uniform"|"green", "sets": [...]}] – chỉ model có gợi ý (0014)
TIME_BUDGET_H = 11.0
VN_SETS = ["vn_test"] + [f"vn_test_{c}" for c in ["quan_phuc", "do_vat_xua", "trang_phuc", "nong_thon",
                                                  "pho_kien_truc", "con_nguoi", "co_bieu_tuong"]]

CODE = Path("/kaggle/working/code")
OUT = Path("/kaggle/working")
DATA = Path("/tmp/dataroot")


def run(cmd, check=True):
    print("+", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(list(map(str, cmd)), check=check).returncode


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


def ckpt(run_name, names):
    for n in names:
        hits = sorted(glob(f"/kaggle/input/**/runs/{run_name}/{n}", recursive=True))
        if hits:
            return hits[0]
    return None


merge_into(DATA, find_root("coco_report.json"))
merge_into(DATA, find_root("vn_report.json"))
# Danh sách phụ sinh từ vn_meta.csv + nhãn quân phục v2 (nếu có trong bundle)
from vnc.labels import build_vn_clean_splits  # noqa: E402
labels_v2 = CODE / "data/labels/quan_phuc_labels_v2.csv"
split_counts = build_vn_clean_splits(DATA / "splits/vn_meta.csv", labels_v2 if labels_v2.exists() else None,
                                     DATA / "splits")
print("VN splits:", split_counts, flush=True)
EXTRA_SETS = [s for s in ("vn_test_clean", "vn_test_quan_phuc_clean", "vn_test_bodoi_oliu",
                          "vn_test_ranri", "vn_test_haiquan_trang")
              if (DATA / "splits" / f"{s}.txt").exists()]
VN_SETS = VN_SETS + EXTRA_SETS
MASKS_FILE = CODE / "data/labels/masks_bodoi_oliu.npz"
MASK_ARGS = ["--masks", str(MASKS_FILE)] if MASKS_FILE.exists() else []
init = ckpt(INIT_RUN, INIT_FILES)
assert init, f"không thấy checkpoint của {INIT_RUN}"
folds = json.loads((DATA / "splits/vicow_folds.json").read_text())
print("Init:", init, flush=True)
if any("clip_ctx" in (CODE / v["config"]).read_text() for v in VARIANTS):
    run([sys.executable, "-m", "pip", "install", "-q", "timm"])

t0 = time.time()
jobs = [(v, k) for v in VARIANTS for k in FOLDS]
for i, (v, k) in enumerate(jobs):
    left = TIME_BUDGET_H - (time.time() - t0) / 3600 - 1.2
    per = left / (len(jobs) - i)
    if per <= 0.2:
        print("Hết thời gian, bỏ", v["tag"], k, flush=True)
        continue
    rc = run([sys.executable, CODE / "scripts/train_pix2pix.py", "--config", CODE / v["config"],
              "--out", OUT / "runs" / f"{v['tag']}_f{k}", "--data-root", DATA, "--fold", k, "--init", init,
              "--time-budget-h", round(per, 2)], check=False)
    if rc:
        print(f"!! {v['tag']} fold {k} lỗi (rc={rc}), chạy tiếp biến thể khác", flush=True)

run([sys.executable, "-m", "pip", "install", "-q", "lpips", "torch-fidelity", "torchmetrics"])
bench = [sys.executable, CODE / "scripts/run_benchmark.py", "--root", DATA, "--inputs", "clean",
         *BENCH_ARGS, *MASK_ARGS]
base_models = []
for b in BASELINES:
    p = ckpt(b["run"], [b["file"]])
    if p:
        base_models.append(f"{b['label']}=pix2pix:{p}")
    else:
        print("Không thấy baseline", b, flush=True)
for k in FOLDS:
    models = list(base_models)
    for v in VARIANTS:
        d = OUT / "runs" / f"{v['tag']}_f{k}"
        for n in ("best", "ema", "final"):
            if (d / f"G_{n}.pt").exists():
                models.append(f"{v['tag']}_f{k}_{n}=pix2pix:{d / f'G_{n}.pt'}")
    film = folds[k]["test_film"]
    run([*bench, "--models", *models, "--sets", f"vicow_{film}", *VN_SETS, "--no-fid",
         "--out", OUT / "bench" / f"fold{k}", "--n-samples", 8], check=False)
    for hb in HINT_BENCH:
        hm = [x for x in models[len(base_models):] if "_final=" in x or "_ema=" in x]
        run([*bench, "--models", *hm, "--sets", *hb["sets"], "--no-fid", "--hints", hb["hints"],
             "--hint-mode", hb["mode"], "--out", OUT / "bench" / f"fold{k}_h{hb['hints']}{hb['mode'][0]}",
             "--n-samples", 6], check=False)
    # COCO (FID, chậm): baseline + bản ema (nếu có) hoặc final của từng biến thể
    coco = list(base_models)
    for v in VARIANTS:
        d = OUT / "runs" / f"{v['tag']}_f{k}"
        pick = "ema" if (d / "G_ema.pt").exists() else "final"
        if (d / f"G_{pick}.pt").exists():
            coco.append(f"{v['tag']}_f{k}_{pick}=pix2pix:{d / f'G_{pick}.pt'}")
    run([*bench, "--models", *coco, "--sets", "coco_test", "--out", OUT / "bench" / f"coco{k}",
         "--n-samples", 4], check=False)

merged = {}
for f in sorted((OUT / "bench").glob("*/results.json")):
    merged.update(json.loads(f.read_text()))
(OUT / "bench" / "results.json").write_text(json.dumps(merged, indent=1))
subprocess.run(["rm", "-rf", str(CODE)])
print(json.dumps({"done": True, "hours": round((time.time() - t0) / 3600, 2)}))
