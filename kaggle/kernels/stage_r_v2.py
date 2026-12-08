# Thân kernel "vnc-stage-r-v2": degradation v2 (vân giấy + lưới in halftone + watermark).
# Động lực: demo trên ảnh người dùng thật (07/12) — ảnh chụp lại bản in/ảnh giấy là đầu vào
# phổ biến nhất nhưng R_v1 không khử được lưới in (không có trong mô hình xuống cấp v1).
#   1) Train Stage R v2 (stage_r_nafnet_v2.yaml, degrade_kinds=v2, ~1,5–2 giờ GPU).
#   2) Train Stage C deg-aware v2 (ft_vn_a2_v3_oliu2x_deg_v2.yaml, khởi tạo từ A2, ~0,75 giờ).
#   3) Sinh tập test "ảnh chụp lại bản in" (print_v2, holdout với v1) cho coco_test + vn_test_clean.
#   4) Benchmark v1 vs v2 trên: (a) tập degraded v1 cũ (kiểm tra không tụt), (b) tập print_v2,
#      (c) ảnh sạch (kiểm tra không phá ảnh sạch).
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
DATA_P = Path("/tmp/dataroot_print")  # root riêng cho tập test print_v2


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
r_v1 = ckpt("stage_r_nafnet", ["R_best.pt", "R_ema.pt"])
c_deg_v1 = ckpt("v3oliu2x_deg_f1", ["G_ema.pt", "G_final.pt"])
assert init_a2 and c_clean and r_v1 and c_deg_v1, \
    f"Thiếu checkpoint: a2={init_a2} c_clean={c_clean} r_v1={r_v1} c_deg_v1={c_deg_v1}"

# 1. Tập test print_v2 TRƯỚC khi train (rẻ, phát hiện lỗi sớm). Root riêng,
#    KHÔNG kế thừa degraded/ v1 và manifest *_degraded.json — chúng là symlink
#    vào /kaggle/input (chỉ-đọc) nên ghi đè sẽ nổ "Read-only file system".
DATA_P.mkdir(parents=True, exist_ok=True)
for p in DATA.iterdir():
    if p.name not in ("degraded", "splits"):
        os.symlink(p, DATA_P / p.name)
(DATA_P / "splits").mkdir()
for f in (DATA / "splits").iterdir():
    if not f.name.endswith("_degraded.json"):
        os.symlink(f, DATA_P / "splits" / f.name)
run([sys.executable, CODE / "scripts/make_degraded_testset.py", "--kinds", "print_v2",
     "--root", DATA, "--list", DATA / "splits/coco_test.txt", DATA / "splits/vn_test_clean.txt",
     "--out", DATA_P])

# 2. Train Stage R v2
r_out = OUT / "runs" / "stage_r_nafnet_v2"
run([sys.executable, CODE / "scripts/train_restorer.py",
     "--config", CODE / "configs/stage_r_nafnet_v2.yaml",
     "--out", r_out, "--data-root", DATA, "--fold", FOLD, "--time-budget-h", "3.0"])
r_v2 = str(r_out / ("R_best.pt" if (r_out / "R_best.pt").exists() else "R_ema.pt"))

# 3. Train Stage C deg-aware v2
c_out = OUT / "runs" / "v3oliu2x_deg_v2_f1"
run([sys.executable, CODE / "scripts/train_pix2pix.py",
     "--config", CODE / "configs/ft_vn_a2_v3_oliu2x_deg_v2.yaml",
     "--out", c_out, "--data-root", DATA, "--fold", FOLD, "--init", init_a2, "--time-budget-h", "1.5"])
c_deg_v2 = str(c_out / ("G_ema.pt" if (c_out / "G_ema.pt").exists() else "G_final.pt"))

# 4. Benchmark
run([sys.executable, "-m", "pip", "install", "-q", "lpips", "torch-fidelity", "torchmetrics"])
models = [
    "gray",
    f"R_v1=restorer:{r_v1}",
    f"R_v2=restorer:{r_v2}",
    f"R1+C_deg1=two_stage:{r_v1}::pix2pix:{c_deg_v1}",
    f"R2+C_deg2=two_stage:{r_v2}::pix2pix:{c_deg_v2}",
    f"R2+C_clean=two_stage:{r_v2}::pix2pix:{c_clean}",
]
bench = [sys.executable, CODE / "scripts/run_benchmark.py",
         "--resize", "keep", "--short", "286"]

# 4a. Tập print_v2 (holdout với v1) – câu hỏi chính
run([*bench, "--root", DATA_P, "--models", *models,
     "--sets", "coco_test", "vn_test_clean", "--inputs", "degraded", "--no-fid",
     "--out", OUT / "bench" / "print_v2", "--n-samples", 10], check=False)

# 4b. Tập degraded v1 cũ + ảnh sạch – kiểm tra không tụt so với v1
run([*bench, "--root", DATA, "--models", *models,
     "--sets", "coco_test", "vn_test_clean", "--inputs", "degraded", "clean", "--no-fid",
     "--out", OUT / "bench" / "v1_regress", "--n-samples", 6], check=False)

merged = {}
for f in sorted((OUT / "bench").glob("*/results.json")):
    merged.update({f"{f.parent.name}:{k}": v for k, v in json.loads(f.read_text()).items()})
(OUT / "bench" / "results.json").write_text(json.dumps(merged, indent=1, ensure_ascii=False))
subprocess.run(["rm", "-rf", str(CODE)])
print(json.dumps({"done": True, "hours": round((time.time() - t0) / 3600, 2)}))
