"""Đo VRAM khi fine-tune generator DDColor (forward + backward + bước Adam, AMP).

Chỉ là ước lượng cận dưới: chưa tính discriminator và perceptual loss (VGG).
Kết quả quyết định batch size / độ phân giải cho DDColor-VN trên T4 (16 GB).

    python scripts/probe_vram.py --variant ddcolor_paper_tiny --out outputs/vram.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vnc.predictors import DDColorPredictor  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="ddcolor_paper_tiny")
    ap.add_argument("--sizes", type=int, nargs="+", default=[256, 512])
    ap.add_argument("--batches", type=int, nargs="+", default=[2, 4, 8, 16])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    assert torch.cuda.is_available(), "cần GPU"
    dev = torch.device("cuda")
    model = DDColorPredictor(a.variant, device=dev).model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    scaler = torch.cuda.amp.GradScaler()
    res = {"gpu": torch.cuda.get_device_name(0),
           "total_GB": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
           "variant": a.variant, "runs": []}
    for s in a.sizes:
        for b in a.batches:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            r = {"size": s, "batch": b}
            try:
                for _ in range(2):
                    x = torch.rand(b, 3, s, s, device=dev)
                    with torch.autocast("cuda", dtype=torch.float16):
                        loss = model(x).float().abs().mean()
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                torch.cuda.synchronize()
                r["peak_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            except torch.cuda.OutOfMemoryError:
                r["peak_GB"] = "OOM"
                opt.zero_grad(set_to_none=True)
            print(r, flush=True)
            res["runs"].append(r)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
