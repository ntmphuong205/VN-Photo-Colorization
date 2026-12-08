"""Train pix2pix tô màu (A0 và các dòng ablation sau này).

    python scripts/train_pix2pix.py --config configs/a0_pix2pix.yaml --out runs/a0_s1 \
        [--data-root /kaggle/input/...] [--seed 2] [--max-iters 300] [--time-budget-h 11]

Đầu ra trong --out (ít file, hợp với Kaggle):
    ckpt_last.pt     G + D + optimizer + scheduler + epoch  (resume tự động nếu có)
    G_final.pt       chỉ generator + config (dùng cho benchmark/demo)
    G_best.pt        generator ở epoch có val L1 thấp nhất (dùng khi fine-tune trên tập nhỏ)

Fine-tune ảnh Việt Nam (decision 0008):
    --init <ckpt_last.pt|G_final.pt>  khởi tạo G (và D nếu có) từ model đã train
    --fold k                          train/val lấy từ data.folds (vd splits/vicow_folds.json), fold k
    data.extra_train / extra_val      danh sách bổ sung (vd splits/vn_train.txt, decision 0011)
    data.mix_list + data.mix_frac     trộn tập phụ (vd COCO train) chiếm mix_frac mỗi epoch, rút mới mỗi epoch

Màu đồ vật (decision 0012):
    loss.l1_rebalance: true           L1 có trọng số theo độ hiếm của màu GT (prior ước lượng từ dữ liệu train)
    model.head: cls + loss.lambda_cls phân loại ab vào 529 bin (CE mềm, cân bằng lại), giải mã annealed mean
    train.head_lr_mult                lr của head mới = lr × hệ số (head chưa train)

Gợi ý màu (decision 0014):
    model.hints: true + data.hints: {p0, p, k_max}   G nhận thêm [a, b, mask]; lúc train rút gợi ý từ ảnh thật
    log.jsonl        loss theo chu kỳ, val L1 theo epoch, tốc độ
    samples/epXX.jpg lưới ảnh val: L | ground truth | dự đoán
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
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vnc.color import AB_SCALE, L_SCALE, lab_norm_to_rgb_torch  # noqa: E402
from vnc.datasets import ColorizationDataset, MixSampler, read_list  # noqa: E402
from vnc.degrade import KINDS, Degrader  # noqa: E402
from vnc.metrics import colorfulness, hue_metrics  # noqa: E402
from vnc.models.pix2pix import (build_discriminator, build_generator, gan_loss,  # noqa: E402
                                linear_lambda, set_requires_grad)


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def _hint_near_mask(real_B: torch.Tensor, hint: torch.Tensor, thresh: float = 0.14) -> torch.Tensor:
    """Trả về mask [B, 1, H, W] ∈ {0, 1}: 1 tại các pixel có màu GT gần với ít nhất 1 điểm gợi ý trong ảnh."""
    b, _, h, w = real_B.shape
    near = real_B.new_zeros(b, 1, h, w)
    for bi in range(b):
        m = hint[bi, 2] > 0.5
        if not m.any():
            continue
        hab = hint[bi, :2, m]  # 2×M
        if hab.shape[1] > 64:
            step = max(1, hab.shape[1] // 64)
            hab = hab[:, ::step][:, :64]
        diff = real_B[bi, :, None] - hab[:, :, None, None]  # 2×K×H×W
        dist = diff.pow(2).sum(0).sqrt().amin(0)            # H×W
        near[bi, 0] = (dist < thresh).to(real_B.dtype)
    return near


def _hint_region_weights(real_B: torch.Tensor, hint: torch.Tensor, boost: float, thresh: float = 0.14) -> torch.Tensor:
    """Tăng trọng số L1 ở các pixel cùng tông màu với điểm gợi ý trong ảnh → khuyến khích lan màu toàn vật thể."""
    if boost <= 1.0:
        return real_B.new_ones(real_B.shape[0], 1, *real_B.shape[-2:])
    near = _hint_near_mask(real_B, hint, thresh=thresh)
    return 1.0 + (boost - 1.0) * near


def _set_frozen_base_eval(G):
    """Giữ mọi module cơ sở đang bị đóng băng (không có tham số requires_grad nào bên trong) ở eval()
    để running stats BatchNorm không bị trôi."""
    for name, mod in G.named_modules():
        if name == "":
            continue
        if any(p.requires_grad for p in mod.parameters(recurse=True)):
            continue
        mod.eval()


@torch.no_grad()
def update_ema(G_ema, G, decay: float):
    for pe, p in zip(G_ema.parameters(), G.parameters()):
        if p.requires_grad:
            pe.mul_(decay).add_(p, alpha=1.0 - decay)
    for be, b in zip(G_ema.buffers(), G.buffers()):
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
def validate(G, loader, dev, n_samples, path) -> dict[str, float]:
    """Đo L1, hue_acc, green_acc, CF/ΔCF trên val + lưu lưới ảnh mẫu. Chế độ train/eval do caller đặt."""
    tot, n, rows = 0.0, 0, []
    hues, greens, cf_p, cf_g, dcfs = [], [], [], [], []
    for b in loader:
        L_in, ab = b["L_in"].to(dev), b["ab"].to(dev)
        L_clean = b["L"].to(dev)
        fake = G(L_in)
        tot += (fake - ab).abs().mean().item() * L_in.shape[0]
        n += L_in.shape[0]
        real_rgb = lab_norm_to_rgb_torch(L_clean, ab)
        pred_rgb = lab_norm_to_rgb_torch(L_clean, fake)
        if len(rows) < n_samples:
            gray = lab_norm_to_rgb_torch(L_clean, torch.zeros_like(ab))
            rows.append(torch.cat([gray, real_rgb, pred_rgb], dim=3)[0].cpu())
        # Metric màu theo ảnh (khớp hoàn toàn run_benchmark.py)
        L_np = ((L_clean[:, 0].cpu().numpy() + 1.0) * L_SCALE)
        ab_gt_np = ab.cpu().numpy().transpose(0, 2, 3, 1) * AB_SCALE
        ab_pr_np = fake.cpu().numpy().transpose(0, 2, 3, 1) * AB_SCALE
        r_u8 = (real_rgb.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)
        p_u8 = (pred_rgb.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)
        for j in range(L_in.shape[0]):
            lab_g = np.concatenate([L_np[j, ..., None], ab_gt_np[j]], axis=-1)
            lab_p = np.concatenate([L_np[j, ..., None], ab_pr_np[j]], axis=-1)
            hm = hue_metrics(lab_p, lab_g)
            if not np.isnan(hm["hue_acc"]):
                hues.append(hm["hue_acc"])
            if not np.isnan(hm["green_acc"]):
                greens.append(hm["green_acc"])
            cg, cp = colorfulness(r_u8[j]), colorfulness(p_u8[j])
            cf_g.append(cg); cf_p.append(cp); dcfs.append(abs(cp - cg))
    if rows:
        grid = _pad_rows(rows).clamp(0, 1).permute(1, 2, 0).numpy()
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((grid * 255 + 0.5).astype(np.uint8)).save(path, quality=88)
    val_l1 = tot / max(n, 1)
    val_hue = float(np.mean(hues)) if hues else float("nan")
    val_green = float(np.mean(greens)) if greens else float("nan")
    val_dcf = float(np.mean(dcfs)) if dcfs else 0.0
    # Tiêu chí tổng hợp (0013 A2): ưu tiên đúng tông màu, phạt lệch độ rực (cả quá nhạt lẫn quá gắt)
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


def _select_value(val_stats: dict, metric: str) -> float:
    """Giá trị càng CAO càng tốt để chọn G_best."""
    if metric == "hue_dcf":
        return float(val_stats["val_score"])
    return -float(val_stats["val_l1_ab"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-iters", type=int, default=None, help="dừng sớm (chạy thử / đo tốc độ)")
    ap.add_argument("--limit-train", type=int, default=None, help="chỉ dùng N ảnh train (chạy thử)")
    ap.add_argument("--time-budget-h", type=float, default=None, help="dừng an toàn trước giới hạn phiên")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--init", type=Path, default=None, help="checkpoint khởi tạo G (+D) cho fine-tune")
    ap.add_argument("--fold", type=int, default=None, help="dùng fold k trong data.folds")
    a = ap.parse_args()

    cfg = yaml.safe_load(a.config.read_text())
    if a.seed is not None:
        cfg["seed"] = a.seed
    if a.data_root is not None:
        cfg["data"]["root"] = str(a.data_root)
    if a.workers is not None:
        cfg["train"]["workers"] = a.workers
    if a.fold is not None:
        cfg["data"]["fold"] = a.fold
    if a.init is not None:
        cfg["init"] = str(a.init)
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
    if d.get("folds"):  # chia theo phim (LOFO), không đụng tới phim test của fold
        fold = json.loads((root / d["folds"]).read_text())[d["fold"]]
        train_files, val_files = fold["train"], fold["val"]
    else:
        files = read_list(root / d["train_list"])
        val_files, train_files = files[-d["val_n"]:], files[: -d["val_n"]]
    train_files = list(train_files) + [f for x in d.get("extra_train", []) for f in read_list(root / x)]
    val_files = list(val_files) + [f for x in d.get("extra_val", []) for f in read_list(root / x)]
    if a.limit_train:
        train_files = train_files[: a.limit_train]
    ds_kw = dict(size=d["size"], train=True, degrade_p=d.get("degrade_p", 0.0), load_size=d.get("load_size"),
                 degrader=Degrader(kinds=KINDS[d.get("degrade_kinds", "v1")]),
                 hints=d.get("hints"), aug=d.get("aug"))  # gợi ý màu (0014) + augmentation nhẹ
    ds = ColorizationDataset(root, train_files, **ds_kw)
    vds = ColorizationDataset(root, val_files, size=d["size"], train=False,
                              keep_aspect=d.get("val_keep_aspect", False),
                              short=d.get("val_short", 286))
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

    G, D = build_generator(m).to(dev), build_discriminator(m).to(dev)
    if cfg.get("init"):
        ck0 = torch.load(cfg["init"], map_location="cpu", weights_only=False)
        partial = (
            m.get("head") == "cls"
            or bool(m.get("hints", False))
            or bool(m.get("self_attention", False))
            or bool(m.get("clip_ctx", False))
        )
        g_state = ck0["G_ema"] if (t.get("init_ema", False) and "G_ema" in ck0) else ck0["G"]
        missing, unexpected = G.load_state_dict(g_state, strict=not partial)
        if missing or unexpected:
            emit({"event": "init_partial", "missing": missing, "unexpected": unexpected})
        if "D" in ck0:
            D.load_state_dict(ck0["D"])
        emit({"event": "init", "from": cfg["init"], "D_loaded": "D" in ck0,
              "from_ema": bool(t.get("init_ema", False) and "G_ema" in ck0)})
        del ck0
    crit_gan, crit_l1 = gan_loss(lo["gan_mode"]).to(dev), torch.nn.L1Loss()
    # Cải tiến (mặc định tắt -> A0 giữ nguyên paper)
    lam_perc, lam_cf = lo.get("lambda_perc", 0.0), lo.get("lambda_cf", 0.0)
    lam_gan = lo.get("lambda_gan", 1.0)
    warmup_epochs = t.get("warmup_epochs", 0)  # A1: G chỉ học loss tái tạo, chưa có D (ý tưởng NoGAN)
    infer_mode = m.get("infer_mode", "paper")   # paper: G.train() khi suy luận; eval: G.eval()
    perc = None
    if lam_perc > 0:
        from vnc.models.improved import PerceptualLoss

        perc = PerceptualLoss().to(dev)
    if lam_cf > 0:
        from vnc.models.improved import colorfulness_loss
    lam_cls, l1_rebal = lo.get("lambda_cls", 0.0), lo.get("l1_rebalance", False)
    w_bins = None
    if lam_cls > 0 or l1_rebal:
        from vnc import abbins

        prior_path = a.out / "prior.npy"
        if prior_path.exists():
            prior = np.load(prior_path)
        else:
            pl = DataLoader(ds, batch_size=16, shuffle=True, num_workers=t["workers"],
                            generator=torch.Generator().manual_seed(cfg["seed"]))
            prior = abbins.estimate_prior(pl, n_batches=lo.get("prior_batches", 100))
            np.save(prior_path, prior)
        w_bins = torch.from_numpy(abbins.rebalance_weights(prior, lo.get("rebalance_lambda", 0.5))).to(dev)
        emit({"event": "prior", "w_min": round(w_bins.min().item(), 3), "w_max": round(w_bins.max().item(), 3)})
    # lớp mới (chưa có trong checkpoint khởi tạo): head phân loại, lớp gợi ý, CLIP fusion, self-attention → lr × head_lr_mult
    freeze_base = bool(t.get("freeze_base", False))
    freeze_base_epochs = int(t.get("freeze_base_epochs", 0))
    head_params = list(G.cls_head.parameters()) if lam_cls > 0 else []
    if m.get("hints", False):
        head_params += [p for n, p in G.named_parameters() if n.startswith("hint_")]
    if not freeze_base:
        if m.get("clip_ctx", False):
            head_params += [p for n, p in G.named_parameters() if n.startswith("clip_fuse_")]
        if m.get("self_attention", False):
            head_params += [p for n, p in G.named_parameters() if n.startswith("attn.")]
    # khử trùng trong trường hợp hiếm
    seen_hp, uniq_hp = set(), []
    for p in head_params:
        if id(p) not in seen_hp:
            seen_hp.add(id(p))
            uniq_hp.append(p)
    head_params = uniq_hp
    hp_ids = seen_hp
    base_params = [p for p in G.parameters() if id(p) not in hp_ids]
    if freeze_base:
        assert head_params, "freeze_base=True yêu cầu có lớp mới (hint_* hoặc cls_head) để train"
        for p in base_params:
            p.requires_grad_(False)
        groups = [{"params": head_params, "lr": t["lr"] * t.get("head_lr_mult", 1.0)}]
    else:
        groups = [{"params": base_params}]
        if head_params:
            groups.append({"params": head_params, "lr": t["lr"] * t.get("head_lr_mult", 1.0)})
    hint_region_w = float(lo.get("hint_region_w", 1.0))
    anchor_unhinted_w = float(lo.get("anchor_unhinted_w", 0.0))
    optG = torch.optim.Adam(groups, lr=t["lr"], betas=(t["beta1"], 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=t["lr"], betas=(t["beta1"], 0.999))
    lam = linear_lambda(t["epochs"], t["epochs_decay"])
    schG = torch.optim.lr_scheduler.LambdaLR(optG, lam)
    schD = torch.optim.lr_scheduler.LambdaLR(optD, lam)
    total_epochs = t["epochs"] + t["epochs_decay"]

    ema_decay = float(t.get("ema_decay", 0.0))
    G_ema = None
    if ema_decay > 0:
        G_ema = copy.deepcopy(G).eval()
        set_requires_grad(G_ema, False)
    best_metric = t.get("best_metric", "l1")  # "l1" (cũ) | "hue_dcf" (mới, chống chọn ảnh nhạt)

    start_epoch, step = 0, 0
    ck_path = a.out / "ckpt_last.pt"
    if ck_path.exists():
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"])
        if G_ema is not None and "G_ema" in ck:
            G_ema.load_state_dict(ck["G_ema"])
        optG.load_state_dict(ck["optG"]); optD.load_state_dict(ck["optD"])
        schG.load_state_dict(ck["schG"]); schD.load_state_dict(ck["schD"])
        start_epoch, step = ck["epoch"] + 1, ck["step"]
        torch.set_rng_state(ck["torch_rng"]); g.set_state(ck["loader_rng"])
        emit({"event": "resume", "epoch": start_epoch, "step": step})

    n_params = {"G": sum(p.numel() for p in G.parameters()), "D": sum(p.numel() for p in D.parameters())}
    emit({"event": "start", "device": str(dev), "n_train": len(ds) - n_mix, "n_mix_pool": n_mix,
          "n_per_epoch": len(loader.sampler) if n_mix else len(ds), "n_val": len(vds),
          "epochs": total_epochs, "seed": cfg["seed"], "params": n_params,
          "ema_decay": ema_decay, "best_metric": best_metric})
    t_start, stop, epoch = time.time(), False, start_epoch - 1
    best_path = a.out / "G_best.pt"
    if best_path.exists():
        ckb = torch.load(best_path, map_location="cpu", weights_only=False)
        best = ckb.get("best_val", -ckb["val_l1_ab"])
    else:
        best = float("-inf")
    if cfg.get("init") and start_epoch == 0 and not best_path.exists():
        # mốc "chưa fine-tune" trên val của fold; G_best khởi đầu là model gốc
        G_eval = G_ema if G_ema is not None else G
        if infer_mode == "eval":
            G_eval.eval()
        v0 = validate(G_eval, vloader, dev, t["n_val_samples"], a.out / "samples" / "init.jpg")
        emit({"event": "init_val", **v0})
        if m.get("head") != "cls":  # head mới chưa train -> ra gần xám, không dùng làm mốc G_best
            best = _select_value(v0, best_metric)
            torch.save({"G": G_eval.state_dict(), "config": cfg, "epoch": -1, "step": 0,
                        "best_metric": best_metric, "best_val": best, **v0}, best_path)

    for epoch in range(start_epoch, total_epochs):
        cur_freeze = freeze_base or (epoch < freeze_base_epochs)
        if not freeze_base and freeze_base_epochs > 0:
            for p in base_params:
                p.requires_grad_(not cur_freeze)
        G.train(); D.train()
        if cur_freeze:
            _set_frozen_base_eval(G)
        use_gan = epoch >= warmup_epochs and lam_gan > 0  # lambda_gan = 0: bỏ hẳn D (0012 vòng 3)
        acc = {"D": 0.0, "G_GAN": 0.0, "G_L1": 0.0, "G_perc": 0.0, "G_cf": 0.0, "G_cls": 0.0, "G_anc": 0.0}
        cnt, t_ep, t_win = 0, time.time(), time.time()
        for b in loader:
            real_A, real_B = b["L_in"].to(dev, non_blocking=True), b["ab"].to(dev, non_blocking=True)
            hint = b["hint"].to(dev, non_blocking=True) if "hint" in b else None
            g_args = (real_A, hint) if hint is not None else (real_A,)
            if lam_cls > 0:
                logits = G.logits(*g_args)
                fake_B = G.decode(logits, real_A.shape[-2:])
            else:
                fake_B = G(*g_args)
            # --- D: phân biệt [L, ab thật] với [L, ab giả]
            zero = torch.zeros((), device=dev)
            loss_D = zero
            if use_gan:
                set_requires_grad(D, True)
                optD.zero_grad(set_to_none=True)
                loss_D = 0.5 * (crit_gan(D(torch.cat([real_A, fake_B.detach()], 1)), False)
                                + crit_gan(D(torch.cat([real_A, real_B], 1)), True))
                loss_D.backward()
                optD.step()
            # --- G: lừa D + bám ground truth (L1) [+ perceptual + colorfulness]
            set_requires_grad(D, False)
            optG.zero_grad(set_to_none=True)
            loss_G_GAN = crit_gan(D(torch.cat([real_A, fake_B], 1)), True) * lam_gan if use_gan else zero
            near_mask = None
            if l1_rebal:
                w_pix = w_bins[abbins.nearest_bin(real_B)].unsqueeze(1)
                loss_G_L1 = (w_pix * (fake_B - real_B).abs()).mean() * lo["lambda_l1"]
            elif hint is not None and (hint_region_w > 1.0 or anchor_unhinted_w > 0.0):
                near_mask = _hint_near_mask(real_B, hint)
                w_pix = 1.0 + (max(hint_region_w, 1.0) - 1.0) * near_mask
                # Khi có anchor_unhinted_w (H3b): vùng KHÔNG chấm học bám màu tự động base_ab,
                # còn L1 với GT tập trung vào vùng cùng vật thể được chấm → hết nhạt da mặt/cờ đỏ!
                if anchor_unhinted_w > 0.0:
                    loss_G_L1 = (near_mask * (fake_B - real_B).abs()).mean() * (lo["lambda_l1"] * max(hint_region_w, 1.0))
                else:
                    loss_G_L1 = (w_pix * (fake_B - real_B).abs()).mean() * lo["lambda_l1"]
            else:
                loss_G_L1 = crit_l1(fake_B, real_B) * lo["lambda_l1"]
            loss_anc = zero
            if hint is not None and anchor_unhinted_w > 0.0:
                if near_mask is None:
                    near_mask = _hint_near_mask(real_B, hint)
                far_mask = 1.0 - near_mask
                with torch.no_grad():
                    base_ab = G(real_A, None)
                loss_anc = (far_mask * (fake_B - base_ab).abs()).mean() * anchor_unhinted_w
            loss_cls = zero
            if lam_cls > 0:
                ab_s = F.avg_pool2d(real_B, real_B.shape[-1] // logits.shape[-1])
                target = abbins.soft_encode(ab_s, G.bins)
                ce = -(target * F.log_softmax(logits, dim=1)).sum(1)
                loss_cls = (w_bins[abbins.nearest_bin(ab_s)] * ce).mean() * lam_cls
            loss_perc = loss_cf = zero
            if perc is not None or lam_cf > 0:
                L_clean = b["L"].to(dev, non_blocking=True)
                fake_rgb = lab_norm_to_rgb_torch(L_clean, fake_B)
                if perc is not None:
                    loss_perc = perc(fake_rgb, lab_norm_to_rgb_torch(L_clean, real_B)) * lam_perc
                if lam_cf > 0:
                    loss_cf = colorfulness_loss(fake_rgb) * lam_cf
            (loss_G_GAN + loss_G_L1 + loss_perc + loss_cf + loss_cls + loss_anc).backward()
            optG.step()
            if G_ema is not None:
                update_ema(G_ema, G, ema_decay)

            step += 1
            cnt += 1
            acc["D"] += loss_D.item(); acc["G_GAN"] += loss_G_GAN.item(); acc["G_L1"] += loss_G_L1.item()
            acc["G_perc"] += loss_perc.item(); acc["G_cf"] += loss_cf.item(); acc["G_cls"] += loss_cls.item()
            acc["G_anc"] += loss_anc.item()
            if step % t["log_every"] == 0:
                dt = time.time() - t_win
                emit({"epoch": epoch, "step": step, **{k: round(v / cnt, 4) for k, v in acc.items()},
                      "it_s": round(t["log_every"] / dt, 2), "lr": optG.param_groups[0]["lr"]})
                t_win = time.time()
            if a.max_iters and step >= a.max_iters:
                stop = True
                break
            if a.time_budget_h and time.time() - t_start > a.time_budget_h * 3600:
                stop = True
                break

        G_eval = G_ema if G_ema is not None else G
        if infer_mode == "eval":
            G_eval.eval()
        else:
            G_eval.train()
        val_stats = validate(G_eval, vloader, dev, t["n_val_samples"], a.out / "samples" / f"ep{epoch:02d}.jpg")
        schG.step(); schD.step()
        cur_val = _select_value(val_stats, best_metric)
        if cur_val > best:
            best = cur_val
            torch.save({"G": G_eval.state_dict(), "config": cfg, "epoch": epoch, "step": step,
                        "best_metric": best_metric, "best_val": best, **val_stats}, best_path)
        emit({"event": "epoch_end", "epoch": epoch, "step": step, **val_stats,
              "epoch_min": round((time.time() - t_ep) / 60, 2), "iters": cnt,
              **{k: round(v / max(cnt, 1), 4) for k, v in acc.items()}})
        if not stop:  # chỉ lưu ckpt khi epoch trọn vẹn -> resume sạch theo epoch
            ck_obj = {"G": G.state_dict(), "D": D.state_dict(), "optG": optG.state_dict(),
                      "optD": optD.state_dict(), "schG": schG.state_dict(), "schD": schD.state_dict(),
                      "epoch": epoch, "step": step, "torch_rng": torch.get_rng_state(),
                      "loader_rng": g.get_state(), "config": cfg}
            if G_ema is not None:
                ck_obj["G_ema"] = G_ema.state_dict()
            torch.save(ck_obj, ck_path)
        if stop:
            break

    torch.save({"G": G.state_dict(), "config": cfg, "epoch": epoch, "step": step,
                "finished": not stop}, a.out / "G_final.pt")
    if G_ema is not None:
        torch.save({"G": G_ema.state_dict(), "config": cfg, "epoch": epoch, "step": step,
                    "finished": not stop, "ema_decay": ema_decay}, a.out / "G_ema.pt")
    emit({"event": "done", "finished": not stop, "hours": round((time.time() - t_start) / 3600, 3)})


if __name__ == "__main__":
    main()
