"""Fine-tune DDColor-tiny trên dữ liệu Việt Nam (DDColor-VN, specs/decisions/0003 & Bước 4).

Chiến lược 2 pha theo 0003 (vì checkpoint DDColor công khai chỉ có G, không có D):
  - Pha 1 (`d_warmup_iters`): đóng băng G, train PatchGAN D (70×70) để D làm quen trước.
  - Pha 2 (`epochs`): mở G với differential LR (encoder 2e-6, decoder 2e-5), batch 8 × grad_accum 2,
    AMP fp16, loss = L1 + Perceptual + lambda_gan * GAN, EMA (`G_ema.pt`), chọn `G_best.pt` theo `hue_dcf`.

Hỗ trợ `--mock-model` để chạy smoke test cục bộ không cần tải HuggingFace/DDColor.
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
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vnc.color import AB_SCALE, L_SCALE, lab_norm_to_rgb_torch  # noqa: E402
from vnc.datasets import ColorizationDataset, MixSampler, read_list  # noqa: E402
from vnc.metrics import colorfulness, hue_metrics  # noqa: E402
from vnc.models.improved import PerceptualLoss  # noqa: E402
from vnc.models.pix2pix import build_discriminator, gan_loss, set_requires_grad  # noqa: E402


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


class _MockDDColor(nn.Module):
    """Model giả siêu nhẹ 3→2 (xuất ab đơn vị Lab) chỉ dùng để smoke-test cục bộ."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv2d(3, 16, 3, padding=1)
        self.decoder = nn.Sequential(nn.ReLU(True), nn.Conv2d(16, 2, 3, padding=1))

    def forward(self, x):
        return torch.tanh(self.decoder(self.encoder(x))) * 110.0


def load_ddcolor_generator(variant: str, dev: torch.device, mock: bool = False) -> nn.Module:
    if mock:
        return _MockDDColor().to(dev)
    from vnc.predictors import DDColorPredictor

    return DDColorPredictor(variant, device=dev).model


@torch.no_grad()
def update_ema(G_ema, G, decay: float):
    for pe, p in zip(G_ema.parameters(), G.parameters()):
        pe.mul_(decay).add_(p, alpha=1.0 - decay)
    for be, b in zip(G_ema.buffers(), G.buffers()):
        be.copy_(b)


@torch.no_grad()
def validate(G, loader, dev, n_samples: int, path: Path) -> dict[str, float]:
    G.eval()
    tot, n, rows = 0.0, 0, []
    hues, greens, cf_p, cf_g, dcfs = [], [], [], [], []
    for b in loader:
        L = b["L"].to(dev)
        ab = b["ab"].to(dev)
        gray_rgb = lab_norm_to_rgb_torch(L, torch.zeros_like(ab))
        fake = (G(gray_rgb).float() / AB_SCALE).clamp(-1.0, 1.0)
        tot += (fake - ab).abs().mean().item() * L.shape[0]
        n += L.shape[0]
        real_rgb = lab_norm_to_rgb_torch(L, ab)
        pred_rgb = lab_norm_to_rgb_torch(L, fake)
        if len(rows) < n_samples:
            rows.append(torch.cat([gray_rgb, real_rgb, pred_rgb], dim=3)[0].cpu())
        L_np = (L[:, 0].cpu().numpy() + 1.0) * L_SCALE
        ab_g = ab.cpu().numpy().transpose(0, 2, 3, 1) * AB_SCALE
        ab_p = fake.cpu().numpy().transpose(0, 2, 3, 1) * AB_SCALE
        r_u8 = (real_rgb.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)
        p_u8 = (pred_rgb.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)
        for j in range(L.shape[0]):
            lab_g = np.concatenate([L_np[j, ..., None], ab_g[j]], axis=-1)
            lab_p = np.concatenate([L_np[j, ..., None], ab_p[j]], axis=-1)
            hm = hue_metrics(lab_p, lab_g)
            if not np.isnan(hm["hue_acc"]):
                hues.append(hm["hue_acc"])
            if not np.isnan(hm["green_acc"]):
                greens.append(hm["green_acc"])
            cg, cp = colorfulness(r_u8[j]), colorfulness(p_u8[j])
            cf_g.append(cg); cf_p.append(cp); dcfs.append(abs(cp - cg))
    if rows:
        grid = torch.cat(rows, dim=1).clamp(0, 1).permute(1, 2, 0).numpy()
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((grid * 255 + 0.5).astype(np.uint8)).save(path, quality=88)
    val_l1 = tot / max(n, 1)
    val_hue = float(np.mean(hues)) if hues else float("nan")
    val_green = float(np.mean(greens)) if greens else float("nan")
    val_dcf = float(np.mean(dcfs)) if dcfs else 0.0
    val_score = (val_hue - 0.008 * val_dcf) if not np.isnan(val_hue) else -val_l1
    return {
        "val_l1_ab": round(val_l1, 5),
        "val_hue_acc": round(val_hue, 4) if not np.isnan(val_hue) else None,
        "val_green_acc": round(val_green, 4) if not np.isnan(val_green) else None,
        "val_cf_pred": round(float(np.mean(cf_p)), 2) if cf_p else None,
        "val_cf_gt": round(float(np.mean(cf_g)), 2) if cf_g else None,
        "val_dcf": round(val_dcf, 2),
        "val_score": round(val_score, 5),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-iters", type=int, default=None)
    ap.add_argument("--time-budget-h", type=float, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--mock-model", action="store_true", help="dùng mạng giả nhẹ để smoke test offline")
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
    fold = json.loads((root / d["folds"]).read_text())[d["fold"]]
    train_files = list(fold["train"]) + [f for x in d.get("extra_train", []) for f in read_list(root / x)]
    val_files = list(fold["val"]) + [f for x in d.get("extra_val", []) for f in read_list(root / x)]

    ds_kw = dict(size=d["size"], train=True, degrade_p=d.get("degrade_p", 0.0),
                 load_size=d.get("load_size", 286), aug=d.get("aug"))
    ds = ColorizationDataset(root, train_files, **ds_kw)
    vds = ColorizationDataset(root, val_files, size=d["size"], train=False)
    g = torch.Generator().manual_seed(cfg["seed"])
    n_mix = 0
    if d.get("mix_list"):
        mix_ds = ColorizationDataset(root, read_list(root / d["mix_list"]), **ds_kw)
        n_mix = len(mix_ds)
        sampler = MixSampler(len(ds), n_mix, d["mix_frac"], generator=g)
        ds = torch.utils.data.ConcatDataset([ds, mix_ds])
    loader = DataLoader(ds, batch_size=t["batch_size"], num_workers=t["workers"],
                        drop_last=True, generator=g, persistent_workers=t["workers"] > 0,
                        pin_memory=dev.type == "cuda",
                        **({"sampler": sampler} if n_mix else {"shuffle": True}))
    vloader = DataLoader(vds, batch_size=1, shuffle=False, num_workers=min(2, t["workers"]))

    G = load_ddcolor_generator(m["variant"], dev, mock=a.mock_model)
    D = build_discriminator({"netD": "basic", "n_layers_D": 3, "ndf": 64, "norm": "batch"}).to(dev)
    ema_decay = float(t.get("ema_decay", 0.995))
    G_ema = copy.deepcopy(G).eval() if ema_decay > 0 else None
    if G_ema is not None:
        set_requires_grad(G_ema, False)

    # Differential LR: encoder học chậm để không quên ImageNet; decoder/query học nhanh hơn
    enc_p, dec_p = [], []
    for name, p in G.named_parameters():
        (enc_p if "encoder" in name else dec_p).append(p)
    param_groups = []
    if enc_p:
        param_groups.append({"params": enc_p, "lr": t["lr_encoder"]})
    if dec_p:
        param_groups.append({"params": dec_p, "lr": t["lr_decoder"]})
    optG = torch.optim.AdamW(param_groups, weight_decay=t.get("weight_decay", 1e-4), betas=(0.9, 0.99))
    optD = torch.optim.Adam(D.parameters(), lr=t.get("lr_D", 1e-4), betas=(0.5, 0.999))
    crit_gan = gan_loss(lo.get("gan_mode", "vanilla")).to(dev)
    lam_l1 = float(lo.get("lambda_l1", 100.0))
    lam_perc = float(lo.get("lambda_perc", 45.0))
    lam_gan = float(lo.get("lambda_gan", 0.1))
    perc = PerceptualLoss().to(dev) if lam_perc > 0 else None

    use_amp = bool(t.get("amp", True)) and dev.type == "cuda"
    scalerG = torch.amp.GradScaler("cuda", enabled=use_amp)
    scalerD = torch.amp.GradScaler("cuda", enabled=use_amp)
    grad_accum = int(t.get("grad_accum", 2))
    d_warmup_iters = int(t.get("d_warmup_iters", 1000)) if lam_gan > 0 else 0
    total_epochs = int(t["epochs"])

    n_params = {"G": sum(p.numel() for p in G.parameters()), "D": sum(p.numel() for p in D.parameters())}
    emit({"event": "start", "device": str(dev), "variant": m["variant"], "n_train": len(ds) - n_mix,
          "n_per_epoch": len(loader.sampler) if n_mix else len(ds), "n_val": len(vds),
          "epochs": total_epochs, "d_warmup_iters": d_warmup_iters, "params": n_params, "amp": use_amp})

    t_start = time.time()
    # Mốc ban đầu (DDColor gốc trước khi fine-tune)
    v0 = validate(G, vloader, dev, t.get("n_val_samples", 6), a.out / "samples" / "init.jpg")
    emit({"event": "init_val", **v0})
    best_score = v0["val_score"]
    best_path = a.out / "G_best.pt"
    torch.save({"G": G.state_dict(), "config": cfg, "epoch": -1, "step": 0, **v0}, best_path)

    # Pha 1: Warm-up Discriminator (G đóng băng) – theo decision 0003
    if d_warmup_iters > 0:
        G.eval(); D.train()
        set_requires_grad(G, False); set_requires_grad(D, True)
        w_step, d_sum = 0, 0.0
        while w_step < d_warmup_iters:
            for b in loader:
                L = b["L_in"].to(dev, non_blocking=True)
                ab = b["ab"].to(dev, non_blocking=True)
                gray_rgb = lab_norm_to_rgb_torch(L, torch.zeros_like(ab))
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                    fake_ab = (G(gray_rgb).float() / AB_SCALE).clamp(-1.0, 1.0)
                optD.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    loss_D = 0.5 * (crit_gan(D(torch.cat([L, fake_ab], 1)), False)
                                    + crit_gan(D(torch.cat([L, ab], 1)), True))
                scalerD.scale(loss_D).backward()
                scalerD.step(optD); scalerD.update()
                w_step += 1; d_sum += loss_D.item()
                if w_step % 200 == 0 or w_step == d_warmup_iters:
                    emit({"event": "d_warmup", "step": w_step, "D": round(d_sum / w_step, 4)})
                if w_step >= d_warmup_iters or (a.max_iters and w_step >= a.max_iters):
                    break
            if a.max_iters and w_step >= a.max_iters:
                break
        set_requires_grad(G, True)

    # Pha 2: Fine-tune chung G + D với CosineAnnealingLR
    est_opt_steps = max(1, (total_epochs * len(loader)) // grad_accum)
    schG = torch.optim.lr_scheduler.CosineAnnealingLR(optG, T_max=est_opt_steps, eta_min=1e-7)
    step, opt_step, stop, epoch = 0, 0, False, -1
    for epoch in range(total_epochs):
        G.train(); D.train()
        acc = {"D": 0.0, "G_GAN": 0.0, "G_L1": 0.0, "G_perc": 0.0}
        cnt, t_ep, t_win = 0, time.time(), time.time()
        optG.zero_grad(set_to_none=True)
        for bi, b in enumerate(loader):
            L_in = b["L_in"].to(dev, non_blocking=True)
            L_clean = b["L"].to(dev, non_blocking=True)
            ab = b["ab"].to(dev, non_blocking=True)
            gray_rgb = lab_norm_to_rgb_torch(L_in, torch.zeros_like(ab))

            with torch.amp.autocast("cuda", enabled=use_amp):
                fake_ab = (G(gray_rgb).float() / AB_SCALE).clamp(-1.0, 1.0)

            loss_D_val = 0.0
            if lam_gan > 0:
                set_requires_grad(D, True)
                optD.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    loss_D = 0.5 * (crit_gan(D(torch.cat([L_in, fake_ab.detach()], 1)), False)
                                    + crit_gan(D(torch.cat([L_in, ab], 1)), True))
                scalerD.scale(loss_D).backward()
                scalerD.step(optD); scalerD.update()
                loss_D_val = loss_D.item()

            set_requires_grad(D, False)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss_l1 = F.l1_loss(fake_ab, ab) * lam_l1
                loss_gan = crit_gan(D(torch.cat([L_in, fake_ab], 1)), True) * lam_gan if lam_gan > 0 else fake_ab.new_zeros(())
                loss_perc = fake_ab.new_zeros(())
                if perc is not None:
                    pred_rgb = lab_norm_to_rgb_torch(L_clean, fake_ab)
                    real_rgb = lab_norm_to_rgb_torch(L_clean, ab)
                    loss_perc = perc(pred_rgb, real_rgb) * lam_perc
                loss_G = (loss_l1 + loss_perc + loss_gan) / grad_accum
            scalerG.scale(loss_G).backward()

            if (bi + 1) % grad_accum == 0 or (bi + 1) == len(loader):
                scalerG.unscale_(optG)
                torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
                scalerG.step(optG); scalerG.update()
                optG.zero_grad(set_to_none=True)
                schG.step()
                opt_step += 1
                if G_ema is not None:
                    update_ema(G_ema, G, ema_decay)

            step += 1; cnt += 1
            acc["D"] += loss_D_val; acc["G_GAN"] += loss_gan.item()
            acc["G_L1"] += loss_l1.item(); acc["G_perc"] += loss_perc.item()
            if step % t["log_every"] == 0:
                dt = time.time() - t_win
                emit({"epoch": epoch, "step": step, **{k: round(v / cnt, 4) for k, v in acc.items()},
                      "it_s": round(t["log_every"] / max(dt, 1e-6), 2), "lr": round(optG.param_groups[-1]["lr"], 7)})
                t_win = time.time()
            if a.max_iters and step >= a.max_iters:
                stop = True
                break
            if a.time_budget_h and time.time() - t_start > a.time_budget_h * 3600:
                stop = True
                break

        G_eval = G_ema if G_ema is not None else G
        vstats = validate(G_eval, vloader, dev, t.get("n_val_samples", 6), a.out / "samples" / f"ep{epoch:02d}.jpg")
        if vstats["val_score"] > best_score:
            best_score = vstats["val_score"]
            torch.save({"G": G_eval.state_dict(), "config": cfg, "epoch": epoch, "step": step, **vstats}, best_path)
        emit({"event": "epoch_end", "epoch": epoch, "step": step, **vstats,
              "epoch_min": round((time.time() - t_ep) / 60, 2), "iters": cnt,
              **{k: round(v / max(cnt, 1), 4) for k, v in acc.items()}})
        if stop:
            break

    torch.save({"G": G.state_dict(), "config": cfg, "epoch": epoch, "step": step,
                "finished": not stop}, a.out / "G_final.pt")
    if G_ema is not None:
        torch.save({"G": G_ema.state_dict(), "config": cfg, "epoch": epoch, "step": step,
                    "finished": not stop}, a.out / "G_ema.pt")
    emit({"event": "done", "finished": not stop, "hours": round((time.time() - t_start) / 3600, 3)})


if __name__ == "__main__":
    main()
