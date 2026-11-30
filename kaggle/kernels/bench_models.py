# Thân kernel CHỈ CHẤM ĐIỂM (không train) – decision 0013. build_kernel.py thay __MODELS__, __SETS__, __MODES__,
# __COCO__.
#   __MODELS__: [{label, run, file, T?}] – checkpoint lấy từ output các notebook gắn vào (runs/<run>/<file>)
#   __MODES__ : [{tag, resize, short}] – cách đưa ảnh vào G (square = ép vuông như cũ, keep = giữ tỉ lệ)
#   __COCO__  : nhãn các model cần chấm thêm COCO (FID; ảnh COCO vuông nên chỉ chấm 1 lần)
import json
import os
import subprocess
import sys
import time
from glob import glob
from pathlib import Path

MODELS = __MODELS__
SETS = __SETS__
MODES = __MODES__
COCO = __COCO__

CODE = Path("/kaggle/working/code")
OUT = Path("/kaggle/working")
DATA = Path("/tmp/dataroot")


def run(cmd):
    print("+", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(list(map(str, cmd))).returncode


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


merge_into(DATA, find_root("coco_report.json"))
merge_into(DATA, find_root("vn_report.json"))
t0 = time.time()
specs = {}
for m in MODELS:
    hits = sorted(glob(f"/kaggle/input/**/runs/{m['run']}/{m['file']}", recursive=True))
    if not hits:
        print("!! không thấy", m, flush=True)
        continue
    specs[m["label"]] = f"{m['label']}=pix2pix:{hits[0]}" + (f"?T={m['T']}" if m.get("T") else "")
print(json.dumps(specs, indent=1), flush=True)

run([sys.executable, "-m", "pip", "install", "-q", "lpips", "torch-fidelity", "torchmetrics"])
bench = [sys.executable, CODE / "scripts/run_benchmark.py", "--root", DATA, "--inputs", "clean"]
for md in MODES:
    extra = ["--resize", md["resize"]] + (["--short", md["short"]] if md.get("short") else [])
    run([*bench, "--models", *specs.values(), "--sets", *SETS, "--no-fid", *extra,
         "--out", OUT / "bench" / md["tag"], "--n-samples", 6])
coco = [specs[k] for k in COCO if k in specs]
if coco:
    run([*bench, "--models", *coco, "--sets", "coco_test", "--out", OUT / "bench" / "coco", "--n-samples", 4])

merged = {}
for f in sorted((OUT / "bench").glob("*/results.json")):
    tag = f.parent.name
    merged.update({f"{k}|{tag}": v for k, v in json.loads(f.read_text()).items()})
(OUT / "bench" / "results.json").write_text(json.dumps(merged, indent=1))
subprocess.run(["rm", "-rf", str(CODE)])
print(json.dumps({"done": True, "hours": round((time.time() - t0) / 3600, 2)}))
