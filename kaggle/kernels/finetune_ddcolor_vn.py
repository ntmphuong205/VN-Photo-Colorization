# Thân kernel Bước 4: Fine-tune DDColor-tiny trên dữ liệu sạch VN (DDColor-VN, fold video2)
# và chấm đối chiếu công bằng cùng điều kiện với DDColor gốc và A2-VN v3 (`v3oliu2x_f1_ema`).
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
run([sys.executable, "-m", "pip", "install", "-q", "lpips", "kornia", "torch-fidelity",
     "torchmetrics", "huggingface_hub"])
run(["git", "clone", "-q", "--depth", "1", "https://github.com/piddnad/DDColor",
     CODE / "third_party/DDColor"])

merge_into(DATA, find_root("coco_report.json"))
merge_into(DATA, find_root("vn_report.json"))

from vnc.labels import build_vn_clean_splits  # noqa: E402
labels_v2 = CODE / "data/labels/quan_phuc_labels_v2.csv"
split_counts = build_vn_clean_splits(DATA / "splits/vn_meta.csv", labels_v2, DATA / "splits")
print("VN splits:", split_counts, flush=True)

v3_ema = ckpt("v3oliu2x_f1", ["G_ema.pt", "G_final.pt"])
assert v3_ema, "Không thấy v3oliu2x_f1/G_ema.pt"

# 1. Fine-tune DDColor-VN (fold 1)
dd_out = OUT / "runs" / "ddcolor_vn_f1"
run([sys.executable, CODE / "scripts/train_ddcolor_vn.py",
     "--config", CODE / "configs/ft_vn_ddcolor_tiny.yaml",
     "--out", dd_out, "--data-root", DATA, "--fold", FOLD, "--time-budget-h", "3.0"])

dd_ema = dd_out / ("G_ema.pt" if (dd_out / "G_ema.pt").exists() else "G_final.pt")
dd_best = dd_out / "G_best.pt"

# 2. Benchmark so sánh trực diện DDColor gốc vs DDColor-VN (256 & 512) vs A2-VN v3 (v3oliu2x)
masks = CODE / "data/labels/masks_bodoi_oliu.npz"
models = [
    "ddcolor_tiny_orig=ddcolor_paper_tiny",
    f"ddcolor_vn_ema_256=ddcolor_paper_tiny:{dd_ema}?size=256",
    f"ddcolor_vn_ema_512=ddcolor_paper_tiny:{dd_ema}?size=512",
    f"v3oliu2x_ema=pix2pix:{v3_ema}",
]
if dd_best.exists():
    models.append(f"ddcolor_vn_best_512=ddcolor_paper_tiny:{dd_best}?size=512")

bench = [sys.executable, CODE / "scripts/run_benchmark.py", "--root", DATA,
         "--inputs", "clean", "--resize", "keep", "--short", "286", "--masks", str(masks)]

vn_sets = ["vicow_video2", "vn_test", "vn_test_clean", "vn_test_quan_phuc_clean",
           "vn_test_bodoi_oliu", "vn_test_ranri", "vn_test_haiquan_trang"]
run([*bench, "--models", *models, "--sets", *vn_sets, "--no-fid",
     "--out", OUT / "bench" / "vn_vicow", "--n-samples", 8], check=False)

# COCO FID: so DDColor gốc, DDColor-VN (512 & 256), và v3oliu2x_ema
run([*bench, "--models", *models[:4], "--sets", "coco_test",
     "--out", OUT / "bench" / "coco", "--n-samples", 4], check=False)

merged = {}
for f in sorted((OUT / "bench").glob("*/results.json")):
    merged.update(json.loads(f.read_text()))
(OUT / "bench" / "results.json").write_text(json.dumps(merged, indent=1, ensure_ascii=False))
subprocess.run(["rm", "-rf", str(CODE)])
print(json.dumps({"done": True, "hours": round((time.time() - t0) / 3600, 2)}))
