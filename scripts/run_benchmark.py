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
from vnc.degrade import HOLDOUT_KINDS  # noqa: E402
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
    ap.add_argument("--hints", type=int, default=0, help="số gợi ý màu rút từ GT cho model hỗ trợ gợi ý (0014)")
    ap.add_argument("--hint-mode", default="uniform", choices=["uniform", "green"],
                    help="uniform: vị trí đều; green: trong vùng GT xanh lá (mô phỏng chấm vào quân phục)")
    ap.add_argument("--masks", type=Path, default=None,
                    help="file .npz mặt nạ đối tượng (vd data/labels/masks_bodoi_oliu.npz) để đo mask_green_acc/mask_de_ab")
    a = ap.parse_args()

    dev = pick_device(a.device)
    splits = a.splits or a.root / "splits"
    a.out.mkdir(parents=True, exist_ok=True)
    lp = make_lpips(dev)
    mask_db = dict(np.load(a.masks)) if a.masks and a.masks.exists() else {}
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
            manifest = {}
            if "degraded" in a.inputs:
                mp = splits / f"{sname}_degraded.json"
                if not mp.exists() and sname.startswith("vn_test_"):
                    mp = splits / "vn_test_degraded.json"
                manifest = json.loads(mp.read_text())
            for inp in a.inputs:
                tag = inp + (f"+h{a.hints}{'g' if a.hint_mode == 'green' else ''}"
                             if a.hints and getattr(pred, "supports_hints", False) else "")
                key = f"{mname}|{sname}|{tag}"
                sm = SetMetrics(dev, lpips_net=lp, fid_kid=not a.no_fid)
                sm_seen = SetMetrics(dev, lpips_net=None, fid_kid=False) if inp == "degraded" else None
                sm_hold = SetMetrics(dev, lpips_net=None, fid_kid=False) if inp == "degraded" else None
                t_model, sample_dir = 0.0, a.out / "samples" / mname / sname / tag
                for i, f in enumerate(files):
                    gt = np.asarray(Image.open(a.root / f).convert("RGB"))
                    if inp == "clean":
                        L01 = rgb_to_gray_L(gt)
                    else:
                        L01 = np.asarray(Image.open(a.root / manifest[f]["degraded"]),
                                         dtype=np.float32) / 255.0
                    pts = None
                    if a.hints and getattr(pred, "supports_hints", False):
                        from vnc.color import rgb_to_lab
                        from vnc.degrade import seed_for
                        from vnc.hints import sample_points

                        pts = sample_points(rgb_to_lab(gt)[1], a.hints, np.random.default_rng(seed_for(f)),
                                            mode=a.hint_mode)
                    sync(dev)
                    t0 = time.perf_counter()
                    out = pred.predict(L01, hints=pts) if pts is not None else pred.predict(L01)
                    sync(dev)
                    if i > 0:  # bỏ ảnh đầu (warm-up)
                        t_model += time.perf_counter() - t0
                    m_arr = mask_db.get(f)
                    if m_arr is None:
                        m_arr = mask_db.get(Path(f).stem)
                    sm.add(f, out, gt, mask=m_arr)
                    if inp == "degraded" and sm_seen is not None:
                        ops = set(manifest.get(f, {}).get("ops", []))
                        row_copy = dict(sm.rows[-1])
                        if ops & set(HOLDOUT_KINDS):
                            sm_hold.rows.append(row_copy)
                        else:
                            sm_seen.rows.append(row_copy)
                    if i < a.n_samples:
                        sample_dir.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(np.concatenate([gt, out], axis=1)).save(
                            sample_dir / (Path(f).stem + ".jpg"), quality=90)
                    if (i + 1) % 500 == 0:
                        print(f"  {key}: {i + 1}/{len(files)}", flush=True)
                s = sm.summary()
                if inp == "degraded" and sm_seen is not None:
                    by_deg = {}
                    if sm_seen.rows:
                        by_deg["seen_only"] = sm_seen.summary()
                    if sm_hold.rows:
                        by_deg["with_holdout"] = sm_hold.summary()
                    if by_deg:
                        s["by_degradation"] = by_deg
                s["sec_per_img"] = t_model / max(len(files) - 1, 1)
                s.update(meta)
                results[key] = s
                results_path.write_text(json.dumps(results, indent=1, ensure_ascii=False))
                brief = {k: (round(v["mean"], 4) if isinstance(v, dict) and "mean" in v else v)
                         for k, v in s.items() if k in ("n", "lpips", "dcf", "hue_acc", "green_acc",
                                                        "mask_green_acc", "mask_hue_acc", "mask_de_ab",
                                                        "psnr_L", "fid", "kid")}
                print(key, brief, flush=True)
        del pred
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    print("Đã ghi", results_path)


if __name__ == "__main__":
    main()
