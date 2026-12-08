"""Train Stage R (NAFNetRestorer): phục hồi kênh sáng L_deg → L_clean (decision 0001).

    python scripts/train_restorer.py --config configs/stage_r_nafnet.yaml --out runs/stage_r \
        [--data-root data/sample] [--fold 1] [--max-iters 50] [--time-budget-h 2.5]

Đầu ra:
    ckpt_last.pt  R + R_ema + optimizer + scheduler + epoch (tự resume)
    R_best.pt     checkpoint có val PSNR-L cao nhất trên tập val xuống cấp cố định
    R_ema.pt      trọng số EMA cuối cùng
    R_final.pt    trọng số R cuối cùng
    log.jsonl     log từng bước & từng epoch (val_psnr_L, val_ssim_L, clean_psnr_L)
    samples/      lưới [L_deg | L_gt | L_restored]
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vnc.datasets import ColorizationDataset, read_list  # noqa: E402
from vnc.degrade import KINDS, Degrader, make_test_degrader, seed_for  # noqa: E402
from vnc.models.improved import PerceptualLoss  # noqa: E402
from vnc.models.restorer import MultiScaleSobelLoss, build_restorer, charbonnier_loss  # noqa: E402


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_all(s: int):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


@torch.no_grad()
def update_ema(R_ema, R, decay: float):
    for pe, p in zip(R_ema.parameters(), R.parameters()):
        pe.mul_(decay).add_(p, alpha=1.0 - decay)
    for be, b in zip(R_ema.buffers(), R.buffers()):
        be.copy_(b)


def _pad_rows(rows: list[torch.Tensor]) -> torch.Tensor:
    max_w = max(r.shape[2] for r in rows)
    out = []
    for r in rows:
        if r.shape[2] < max_w:
            r = F.pad(r, (0, max_w - r.shape[2], 0, 0), value=0.15)
        out.append(r)
    return torch.cat(out, dim=1)


@torch.no_grad()
def validate(R, val_items: list[tuple[np.ndarray, np.ndarray]], dev, n_samples: int, path: Path) -> dict[str, float]:
    """Đánh giá R trên tập val cố định (L_deg, L_gt) ở [0, 1]: đo PSNR-L, SSIM-L, và PSNR trên ảnh sạch."""
    R.eval()
    psnrs, ssims, l1s, clean_psnrs, deg_psnrs, rows = [], [], [], [], [], []
    for i, (L_deg01, L_gt01) in enumerate(val_items):
        x = torch.from_numpy(L_deg01 * 2.0 - 1.0)[None, None].to(dev)
        y = R(x)[0, 0].cpu().numpy() * 0.5 + 0.5
        y = np.clip(y, 0.0, 1.0).astype(np.float32)
        psnrs.append(peak_signal_noise_ratio(L_gt01, y, data_range=1.0))
        ssims.append(structural_similarity(L_gt01, y, data_range=1.0))
        deg_psnrs.append(peak_signal_noise_ratio(L_gt01, L_deg01, data_range=1.0))
        l1s.append(float(np.abs(y - L_gt01).mean()))
        if i < 40:
            xc = torch.from_numpy(L_gt01 * 2.0 - 1.0)[None, None].to(dev)
            yc = np.clip(R(xc)[0, 0].cpu().numpy() * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)
            clean_psnrs.append(peak_signal_noise_ratio(L_gt01, yc, data_range=1.0))
        if len(rows) < n_samples:
            trip = np.concatenate([L_deg01, L_gt01, y], axis=1)
            rows.append(torch.from_numpy(np.stack([trip] * 3, axis=0)))
    if rows:
        grid = _pad_rows(rows).clamp(0, 1).permute(1, 2, 0).numpy()
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((grid * 255 + 0.5).astype(np.uint8)).save(path, quality=90)
    return {
        "val_psnr_L": round(float(np.mean(psnrs)), 3),
        "val_ssim_L": round(float(np.mean(ssims)), 4),
        "val_l1_L": round(float(np.mean(l1s)), 5),
        "val_deg_psnr_L": round(float(np.mean(deg_psnrs)), 3),
        "val_clean_psnr_L": round(float(np.mean(clean_psnrs)), 2) if clean_psnrs else None,
    }


def build_val_pairs(root: Path, files: list[str], short: int = 256) -> list[tuple[np.ndarray, np.ndarray]]:
    """Tạo cặp (L_deg01, L_gt01) cố định theo seed từng ảnh để so công bằng giữa mọi epoch."""
    from vnc.color import rgb_to_gray_L

    deg = make_test_degrader()
    pairs = []
    for f in files:
        im = Image.open(root / f).convert("RGB")
        w, h = im.size
        if min(w, h) != short:
            r = short / min(w, h)
            im = im.resize((max(short, round(w * r)), max(short, round(h * r))), Image.BICUBIC)
        L_gt = rgb_to_gray_L(np.asarray(im))
        L_deg, _ = deg(L_gt, np.random.default_rng(seed_for(f)))
        pairs.append((L_deg, L_gt))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-iters", type=int, default=None)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--time-budget-h", type=float, default=None)
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()

    cfg = yaml.safe_load(a.config.read_text())
    if a.seed is not None:
        cfg["seed"] = a.seed
    if a.data_root is not None:
        cfg["data"]["root"] = str(a.data_root)
    if a.fold is not None:
        cfg["data"]["fold"] = a.fold
    if a.workers is not None:
        cfg["train"]["workers"] = a.workers

    d, m, lo, t = cfg["data"], cfg["model"], cfg["loss"], cfg["train"]
    seed_all(cfg["seed"])
    dev = pick_device()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    log = open(a.out / "log.jsonl", "a")

    def emit(rec):
        rec["time"] = round(time.time(), 1)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(rec, flush=True)

    root = Path(d["root"])
    train_files: list[str] = []
    val_files: list[str] = []
    if d.get("train_lists"):
        for lst in d["train_lists"]:
            train_files.extend(read_list(root / lst))
    if d.get("folds"):
        fold = json.loads((root / d["folds"]).read_text())[d["fold"]]
        train_files.extend(fold["train"])
        val_files.extend(fold["val"])
    for lst in d.get("val_lists", []):
        val_files.extend(read_list(root / lst))
    if a.limit_train:
        train_files = train_files[: a.limit_train]
    val_limit = d.get("val_limit")
    if val_limit:
        val_files = val_files[: val_limit]

    ds = ColorizationDataset(
        root, train_files, size=d["size"], load_size=d.get("load_size", d["size"]),
        train=True, degrade_p=d.get("degrade_p", 0.9),
        degrader=Degrader(kinds=KINDS[d.get("degrade_kinds", "v1")]),
        seed=cfg["seed"], aug=d.get("aug"),
    )
    g = torch.Generator().manual_seed(cfg["seed"])
    loader = DataLoader(
        ds, batch_size=t["batch_size"], shuffle=True, num_workers=t["workers"],
        drop_last=True, generator=g, persistent_workers=t["workers"] > 0,
        pin_memory=dev.type == "cuda",
    )
    val_pairs = build_val_pairs(root, val_files, short=d.get("val_short", 256))

    R = build_restorer(m).to(dev)
    ema_decay = float(t.get("ema_decay", 0.995))
    R_ema = copy.deepcopy(R).eval() if ema_decay > 0 else None
    if R_ema is not None:
        for p in R_ema.parameters():
            p.requires_grad_(False)

    sobel = MultiScaleSobelLoss().to(dev)
    lam_edge = float(lo.get("lambda_edge", 0.15))
    lam_perc = float(lo.get("lambda_perc", 0.05))
    perc = PerceptualLoss().to(dev) if lam_perc > 0 else None

    opt = torch.optim.AdamW(R.parameters(), lr=t["lr"], weight_decay=t.get("weight_decay", 1e-4))
    total_epochs = int(t["epochs"])
    total_steps = max(1, total_epochs * len(loader))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=t.get("lr_min", 1e-6))
    use_amp = bool(t.get("amp", True)) and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, step, best_psnr = 0, 0, float("-inf")
    ck_path = a.out / "ckpt_last.pt"
    best_path = a.out / "R_best.pt"
    if best_path.exists():
        best_psnr = torch.load(best_path, map_location="cpu", weights_only=False).get("val_psnr_L", float("-inf"))
    if ck_path.exists():
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        R.load_state_dict(ck["R"])
        if R_ema is not None and "R_ema" in ck:
            R_ema.load_state_dict(ck["R_ema"])
        opt.load_state_dict(ck["opt"])
        sch.load_state_dict(ck["sch"])
        start_epoch, step = ck["epoch"] + 1, ck["step"]
        torch.set_rng_state(ck["torch_rng"])
        g.set_state(ck["loader_rng"])
        emit({"event": "resume", "epoch": start_epoch, "step": step})

    n_params = sum(p.numel() for p in R.parameters())
    emit({"event": "start", "device": str(dev), "n_train": len(ds), "n_val": len(val_pairs),
          "epochs": total_epochs, "params": n_params, "amp": use_amp, "ema_decay": ema_decay})

    t_start, stop, epoch = time.time(), False, start_epoch - 1
    for epoch in range(start_epoch, total_epochs):
        R.train()
        acc = {"charb": 0.0, "edge": 0.0, "perc": 0.0, "tot": 0.0}
        cnt, t_ep, t_win = 0, time.time(), time.time()
        for b in loader:
            L_in = b["L_in"].to(dev, non_blocking=True)
            L_gt = b["L"].to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = R(L_in)
                lc = charbonnier_loss(pred, L_gt)
                le = sobel(pred, L_gt) * lam_edge if lam_edge > 0 else pred.new_zeros(())
                lp = pred.new_zeros(())
                if perc is not None:
                    p3 = ((pred + 1.0) * 0.5).repeat(1, 3, 1, 1)
                    g3 = ((L_gt + 1.0) * 0.5).repeat(1, 3, 1, 1)
                    lp = perc(p3, g3) * lam_perc
                loss = lc + le + lp
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(R.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
            if R_ema is not None:
                update_ema(R_ema, R, ema_decay)

            step += 1
            cnt += 1
            acc["charb"] += lc.item(); acc["edge"] += le.item()
            acc["perc"] += lp.item(); acc["tot"] += loss.item()
            if step % t["log_every"] == 0:
                dt = time.time() - t_win
                emit({"epoch": epoch, "step": step, **{k: round(v / cnt, 5) for k, v in acc.items()},
                      "it_s": round(t["log_every"] / max(dt, 1e-6), 2), "lr": round(opt.param_groups[0]["lr"], 7)})
                t_win = time.time()
            if a.max_iters and step >= a.max_iters:
                stop = True
                break
            if a.time_budget_h and time.time() - t_start > a.time_budget_h * 3600:
                stop = True
                break

        R_eval = R_ema if R_ema is not None else R
        vstats = validate(R_eval, val_pairs, dev, t.get("n_val_samples", 6), a.out / "samples" / f"ep{epoch:02d}.jpg")
        if vstats["val_psnr_L"] > best_psnr:
            best_psnr = vstats["val_psnr_L"]
            torch.save({"R": R_eval.state_dict(), "config": cfg, "epoch": epoch, "step": step, **vstats}, best_path)
        emit({"event": "epoch_end", "epoch": epoch, "step": step, **vstats,
              "epoch_min": round((time.time() - t_ep) / 60, 2), "iters": cnt,
              **{k: round(v / max(cnt, 1), 5) for k, v in acc.items()}})
        if not stop:
            ck_obj = {"R": R.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                      "epoch": epoch, "step": step, "torch_rng": torch.get_rng_state(),
                      "loader_rng": g.get_state(), "config": cfg}
            if R_ema is not None:
                ck_obj["R_ema"] = R_ema.state_dict()
            torch.save(ck_obj, ck_path)
        if stop:
            break

    torch.save({"R": R.state_dict(), "config": cfg, "epoch": epoch, "step": step,
                "finished": not stop}, a.out / "R_final.pt")
    if R_ema is not None:
        torch.save({"R": R_ema.state_dict(), "config": cfg, "epoch": epoch, "step": step,
                    "finished": not stop}, a.out / "R_ema.pt")
    emit({"event": "done", "finished": not stop, "hours": round((time.time() - t_start) / 3600, 3)})


if __name__ == "__main__":
    main()
