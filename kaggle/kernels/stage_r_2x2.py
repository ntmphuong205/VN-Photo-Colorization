# Thân kernel Bước 2: Stage R (NAFNet phục hồi kênh L) + Stage C degradation-aware + Bảng 2×2 (Trục B, decision 0001).
#   1) Train Stage R (NAFNet-small) trên COCO + ViCoW fold 1 + vn_train_clean (~1,5–2 giờ GPU, AMP).
#   2) Train Stage C deg-aware (v3oliu2x + degrade_p=0.5, khởi tạo từ A2, ~0,75 giờ GPU).
#   3) Chấm đầy đủ Bảng 2×2: {Không R, Có R} × {C_clean (v3oliu2x_f1_ema), C_deg (v3oliu2x_deg_f1_ema)}
#      + R_only (xám) + gray trên COCO test (FID), ViCoW video2, vn_test, vn_test_clean, vn_test_bodoi_oliu (có mặt nạ),
#      cả đầu vào degraded (tự tách seen_only vs with_holdout stain/vignette) lẫn clean.
import json
import os
import subprocess
import sys
import time
from glob import glob
from pathlib import Path

FOLD = 1
CODE = Path("/kaggle/working/code")
OUT = Path("/kaggle/working")
DATA = Path("/tmp/dataroot")


def run(cmd, check=True):
    print("+", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(list(map(str, cmd)), check=check).returncode


def merge_into(dst: Path, src: Path):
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


t0 = time.time()
merge_into(DATA, find_root("coco_report.json"))
merge_into(DATA, find_root("vn_report.json"))

from vnc.labels import build_vn_clean_splits  # noqa: E402
labels_v2 = CODE / "data/labels/quan_phuc_labels_v2.csv"
split_counts = build_vn_clean_splits(DATA / "splits/vn_meta.csv", labels_v2, DATA / "splits")
print("VN splits:", split_counts, flush=True)

init_a2 = ckpt("a2_perceptual_s1", ["ckpt_last.pt", "G_final.pt"])
c_clean = ckpt("v3oliu2x_f1", ["G_ema.pt", "G_final.pt"])
assert init_a2 and c_clean, f"Thiếu checkpoint: init_a2={init_a2}, c_clean={c_clean}"
print("init_a2:", init_a2, "\nc_clean:", c_clean, flush=True)

# 1. Train Stage R (NAFNet-small)
r_out = OUT / "runs" / "stage_r_nafnet"
run([sys.executable, CODE / "scripts/train_restorer.py",
     "--config", CODE / "configs/stage_r_nafnet.yaml",
     "--out", r_out, "--data-root", DATA, "--fold", FOLD, "--time-budget-h", "3.0"])
r_ckpt = str(r_out / ("R_best.pt" if (r_out / "R_best.pt").exists() else "R_ema.pt"))
print("Selected Stage R ckpt:", r_ckpt, flush=True)

# 2. Train Stage C degradation-aware (v3oliu2x_deg, fold 1)
c_deg_out = OUT / "runs" / "v3oliu2x_deg_f1"
run([sys.executable, CODE / "scripts/train_pix2pix.py",
     "--config", CODE / "configs/ft_vn_a2_v3_oliu2x_deg.yaml",
     "--out", c_deg_out, "--data-root", DATA, "--fold", FOLD, "--init", init_a2, "--time-budget-h", "1.5"])
c_deg = str(c_deg_out / ("G_ema.pt" if (c_deg_out / "G_ema.pt").exists() else "G_final.pt"))
print("Selected Stage C_deg ckpt:", c_deg, flush=True)

# 3. Benchmark Bảng 2×2 đầy đủ
run([sys.executable, "-m", "pip", "install", "-q", "lpips", "torch-fidelity", "torchmetrics"])
masks = CODE / "data/labels/masks_bodoi_oliu.npz"
models_2x2 = [
    "gray",
    f"R_only=restorer:{r_ckpt}",
    f"C_clean=pix2pix:{c_clean}",
    f"C_deg=pix2pix:{c_deg}",
    f"R+C_clean=two_stage:{r_ckpt}::pix2pix:{c_clean}",
    f"R+C_deg=two_stage:{r_ckpt}::pix2pix:{c_deg}",
]
bench = [sys.executable, CODE / "scripts/run_benchmark.py", "--root", DATA,
         "--resize", "keep", "--short", "286", "--masks", str(masks)]

# 3a. VN + ViCoW (degraded + clean)
run([*bench, "--models", *models_2x2,
     "--sets", "vicow_video2", "vn_test", "vn_test_clean", "vn_test_quan_phuc_clean", "vn_test_bodoi_oliu",
     "--inputs", "degraded", "clean", "--no-fid",
     "--out", OUT / "bench" / "vn_vicow", "--n-samples", 8], check=False)

# 3b. COCO test (degraded + clean, có FID) – 4 ô của bảng 2×2 + R_only
run([*bench, "--models", *models_2x2[1:],
     "--sets", "coco_test", "--inputs", "degraded", "clean",
     "--out", OUT / "bench" / "coco", "--n-samples", 6], check=False)

merged = {}
for f in sorted((OUT / "bench").glob("*/results.json")):
    merged.update(json.loads(f.read_text()))
(OUT / "bench" / "results.json").write_text(json.dumps(merged, indent=1, ensure_ascii=False))
subprocess.run(["rm", "-rf", str(CODE)])
print(json.dumps({"done": True, "hours": round((time.time() - t0) / 3600, 2)}))
