"""Chạy benchmark: (model × tập test × đầu vào sạch/xuống cấp) -> metric JSON.

Đầu vào cho model luôn là kênh L01:
    clean    : L của ảnh màu ground truth
    degraded : ảnh PNG xuống cấp cố định (data/degraded/..., xem make_degraded_testset.py)
Ground truth luôn là ảnh màu sạch. Không lưu toàn bộ ảnh dự đoán (tránh hàng chục
nghìn file trên Kaggle); chỉ lưu vài ảnh mẫu để xem bằng mắt.

    python scripts/run_benchmark.py --root data/sample --models gray ddcolor_paper_tiny \
        --sets coco_test vicow_video3 --out outputs/bench_sample --limit 20
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vnc.color import rgb_to_gray_L  # noqa: E402
from vnc.datasets import read_list  # noqa: E402
from vnc.metrics import SetMetrics, make_lpips  # noqa: E402
from vnc.predictors import build_predictor  # noqa: E402


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--splits", type=Path, default=None, help="mặc định <root>/splits")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--sets", nargs="+", required=True, help="tên file trong splits, không .txt")
    ap.add_argument("--inputs", nargs="+", default=["clean", "degraded"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-samples", type=int, default=6, help="số ảnh mẫu lưu mỗi cấu hình")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-fid", action="store_true")
    ap.add_argument("--resize", default="square", choices=["square", "keep"],
                    help="pix2pix: ép vuông (cũ) hay giữ tỉ lệ khung hình (0013)")
    ap.add_argument("--short", type=int, default=None, help="pix2pix --resize keep: cạnh ngắn khi suy luận")
    a = ap.parse_args()

    dev = pick_device(a.device)
    splits = a.splits or a.root / "splits"
    a.out.mkdir(parents=True, exist_ok=True)
    lp = make_lpips(dev)
    results_path = a.out / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    print("device:", dev, flush=True)

    for spec in a.models:
        kw = {"resize": a.resize, "short": a.short} if "pix2pix:" in spec else {}
        pred = build_predictor(spec, device=dev, **kw)
        mname = pred.name
        meta = {"params": pred.n_params() if hasattr(pred, "n_params") else 0}
        for sname in a.sets:
            files = read_list(splits / f"{sname}.txt")[: a.limit]
            manifest = json.loads((splits / f"{sname}_degraded.json").read_text()) \
                if "degraded" in a.inputs else {}
            for inp in a.inputs:
                key = f"{mname}|{sname}|{inp}"
                sm = SetMetrics(dev, lpips_net=lp, fid_kid=not a.no_fid)
                t_model, sample_dir = 0.0, a.out / "samples" / mname / sname / inp
                for i, f in enumerate(files):
                    gt = np.asarray(Image.open(a.root / f).convert("RGB"))
                    if inp == "clean":
                        L01 = rgb_to_gray_L(gt)
                    else:
                        L01 = np.asarray(Image.open(a.root / manifest[f]["degraded"]),
                                         dtype=np.float32) / 255.0
                    sync(dev)
                    t0 = time.perf_counter()
                    out = pred.predict(L01)
                    sync(dev)
                    if i > 0:  # bỏ ảnh đầu (warm-up)
                        t_model += time.perf_counter() - t0
                    sm.add(f, out, gt)
                    if i < a.n_samples:
                        sample_dir.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(np.concatenate([gt, out], axis=1)).save(
                            sample_dir / (Path(f).stem + ".jpg"), quality=90)
                    if (i + 1) % 500 == 0:
                        print(f"  {key}: {i + 1}/{len(files)}", flush=True)
                s = sm.summary()
                s["sec_per_img"] = t_model / max(len(files) - 1, 1)
                s.update(meta)
                results[key] = s
                results_path.write_text(json.dumps(results, indent=1, ensure_ascii=False))
                brief = {k: (round(v["mean"], 4) if isinstance(v, dict) and "mean" in v else v)
                         for k, v in s.items() if k in ("n", "lpips", "dcf", "hue_acc", "green_acc", "psnr_L", "fid", "kid")}
                print(key, brief, flush=True)
        del pred
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    print("Đã ghi", results_path)


if __name__ == "__main__":
    main()
