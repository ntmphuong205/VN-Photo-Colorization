import numpy as np
import torch

from vnc.color import lab_norm_to_rgb_torch, lab_to_rgb, rgb_to_lab, rgb_to_lab_norm_torch
from vnc.datasets import ColorizationDataset
from vnc.degrade import Degrader, seed_for, make_test_degrader


def _img(seed=0, h=64, w=80):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_lab_roundtrip_numpy():
    rgb = _img()
    L, ab = rgb_to_lab(rgb)
    assert L.shape == (1, 64, 80) and ab.shape == (2, 64, 80)
    assert -1.0 <= L.min() and L.max() <= 1.0
    assert np.abs(ab).max() <= 1.2
    back = lab_to_rgb(L, ab)
    assert np.abs(back.astype(int) - rgb.astype(int)).max() <= 2


def test_lab_numpy_matches_torch():
    rgb = _img(1)
    L, ab = rgb_to_lab(rgb)
    t = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
    Lt, abt = rgb_to_lab_norm_torch(t)
    assert torch.allclose(Lt[0], torch.from_numpy(L), atol=1e-2)
    assert torch.allclose(abt[0], torch.from_numpy(ab), atol=1e-2)
    rgb_t = lab_norm_to_rgb_torch(Lt, abt)
    assert torch.allclose(rgb_t, t, atol=1e-2)


def test_degrader_deterministic_and_range():
    gray = np.linspace(0, 1, 64 * 80, dtype=np.float32).reshape(64, 80)
    d = make_test_degrader()
    a, ka = d(gray, np.random.default_rng(seed_for("x.jpg")))
    b, kb = d(gray, np.random.default_rng(seed_for("x.jpg")))
    assert ka == kb and np.array_equal(a, b)
    assert a.dtype == np.float32 and a.min() >= 0 and a.max() <= 1
    assert len(ka) >= 1


def test_degrader_train_kinds_only():
    d = Degrader()
    gray = np.full((32, 32), 0.5, np.float32)
    for s in range(50):
        _, kinds = d(gray, np.random.default_rng(s))
        assert not {"stain", "vignette"} & set(kinds)


def test_dataset(tmp_path):
    from PIL import Image

    for i in range(3):
        Image.fromarray(_img(i, 300, 400)).save(tmp_path / f"{i}.jpg", quality=95)
    files = [f"{i}.jpg" for i in range(3)]
    ds = ColorizationDataset(tmp_path, files, size=256, train=True, degrade_p=1.0)
    s = ds[0]
    assert s["L"].shape == (1, 256, 256) and s["ab"].shape == (2, 256, 256)
    assert not torch.equal(s["L"], s["L_in"])  # đã xuống cấp
    ev = ColorizationDataset(tmp_path, files, size=256, train=False)
    assert torch.equal(ev[1]["L"], ev[1]["L_in"])
    assert torch.equal(ev[1]["ab"], ev[1]["ab"])


def test_pix2pix_shapes():
    from vnc.models.pix2pix import build_discriminator, build_generator

    m = {"netG": "unet_256", "norm": "batch", "dropout": True}
    G, D = build_generator(m).cpu(), build_discriminator(m).cpu()
    L = torch.rand(2, 1, 256, 256) * 2 - 1
    ab = G(L)
    assert ab.shape == (2, 2, 256, 256) and ab.abs().max() <= 1.0  # tanh
    assert D(torch.cat([L, ab], 1)).shape == (2, 1, 30, 30)  # PatchGAN 70x70 -> lưới 30x30


def test_improved_components():
    from vnc.models.improved import ResNet34UNet, SelfAttention, colorfulness_loss
    from vnc.models.pix2pix import build_discriminator

    G = ResNet34UNet(pretrained=False, self_attention=True)
    L = torch.rand(2, 1, 256, 256) * 2 - 1
    assert G(L).shape == (2, 2, 256, 256)
    x = torch.rand(1, 16, 8, 8)
    assert torch.allclose(SelfAttention(16)(x), x)  # gamma=0 -> identity lúc khởi tạo
    gray = torch.full((2, 3, 32, 32), 0.5)
    assert abs(colorfulness_loss(gray).item() - 1.0) < 1e-3  # ảnh xám: CF = 0 -> loss = 1
    D = build_discriminator({"spectral_norm_D": True, "norm_D": "none"})
    assert any(hasattr(mod, "weight_orig") for mod in D.modules())


def test_group_split_keeps_groups_together_and_balances():
    from vnc.prep import group_split
    rows = []
    for c in ("a", "b"):
        for g in range(60):
            rows += [{"group": f"{c}{g}", "category": c}] * (1 + g % 4)
    rows.append({"group": "a0", "category": "b"})  # group nhiều category
    rows.append({"group": "forced", "category": "a"})
    kw = dict(fracs={"test": 0.15, "val": 0.05}, seed=2026, forced={"forced": "train"})
    out = group_split(rows, **kw)
    assert out["forced"] == "train"
    assert set(out) == {r["group"] for r in rows}
    assert out == group_split(rows, **kw)  # tái lập theo seed
    for c in ("a", "b"):
        rr = [r for r in rows if r["category"] == c]
        frac = sum(out[r["group"]] == "test" for r in rr) / len(rr)
        assert 0.10 <= frac <= 0.22


def test_mix_sampler_uses_all_main_and_fresh_mix():
    from vnc.datasets import MixSampler
    g = torch.Generator().manual_seed(0)
    s = MixSampler(n_main=10, n_mix=100, frac=0.5, generator=g)
    a, b = list(s), list(s)
    assert len(a) == len(s) == 20
    assert sorted(i for i in a if i < 10) == list(range(10))
    assert all(10 <= i < 110 for i in a if i >= 10)
    assert {i for i in a if i >= 10} != {i for i in b if i >= 10}  # rút COCO mới mỗi epoch


def test_abbins_roundtrip_and_cls_generator():
    from vnc import abbins
    from vnc.models.pix2pix import build_generator
    c = abbins.bin_centers()
    assert c.shape == (abbins.Q, 2)
    ab = c[[0, 100, 300]].T.reshape(1, 2, 1, 3)
    assert abbins.nearest_bin(ab).flatten().tolist() == [0, 100, 300]
    p = abbins.soft_encode(ab, c)
    assert torch.allclose(p.sum(1), torch.ones(1, 1, 3), atol=1e-5)
    assert p.argmax(1).flatten().tolist() == [0, 100, 300]
    logits = torch.full((1, abbins.Q, 1, 1), -30.0)
    logits[0, 250] = 30.0
    assert torch.allclose(abbins.annealed_mean(logits, c)[0, :, 0, 0], c[250], atol=1e-4)
    prior = np.full(abbins.Q, 1.0 / abbins.Q)
    prior[0] = 0.5
    prior /= prior.sum()
    w = abbins.rebalance_weights(prior)
    assert w[0] < w[1] and abs((prior * w).sum() - 1) < 1e-5
    G = build_generator({"netG": "resnet34_unet", "head": "cls"}, pretrained=False)
    L = torch.zeros(2, 1, 64, 64)
    assert G.logits(L).shape == (2, abbins.Q, 16, 16)
    out = G(L)
    assert out.shape == (2, 2, 64, 64) and out.abs().max() <= 1.01


def test_hints_sampling_and_zero_init_generator():
    from vnc.hints import rasterize, sample_points
    from vnc.models.pix2pix import build_generator
    ab = np.zeros((2, 40, 60), np.float32)
    ab[0, :, 30:] = -0.2  # nửa phải xanh lá (a<0, b>0)
    ab[1, :, 30:] = 0.3
    rng = np.random.default_rng(0)
    pts = sample_points(ab, 5, rng, mode="green")
    assert len(pts) == 5 and all(x01 >= 0.45 for _, x01, _, _, _ in pts)
    h = rasterize(pts, 80, 120)  # vẽ ở độ phân giải khác
    assert h.shape == (3, 80, 120) and h[2].sum() > 0
    assert np.allclose(h[0][h[2] > 0], -0.2, atol=0.05)
    assert rasterize([], 8, 8).sum() == 0
    torch.manual_seed(0)
    G0 = build_generator({"netG": "resnet34_unet"}, pretrained=False).eval()
    G1 = build_generator({"netG": "resnet34_unet", "hints": True}, pretrained=False).eval()
    missing, unexpected = G1.load_state_dict(G0.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("hint_") for k in missing)
    L = torch.rand(1, 1, 64, 96) * 2 - 1
    hint = torch.from_numpy(rasterize(pts, 64, 96))[None]
    with torch.no_grad():  # lớp gợi ý khởi tạo 0 → y hệt model gốc
        assert torch.allclose(G0(L), G1(L, hint), atol=1e-5)
        assert torch.allclose(G1(L), G1(L, None))


def test_deep_hints_zero_init_and_pooling():
    from vnc.models.improved import _pool_hint
    from vnc.models.pix2pix import build_generator
    torch.manual_seed(0)
    G0 = build_generator({"netG": "resnet34_unet"}, pretrained=False).eval()
    G2 = build_generator({"netG": "resnet34_unet", "hints": "deep"}, pretrained=False).eval()
    missing, unexpected = G2.load_state_dict(G0.state_dict(), strict=False)
    assert not unexpected and set(missing) == {f"hint_{n}.{p}" for n in ("s3", "s4", "b") for p in ("weight", "bias")}
    L = torch.rand(1, 1, 64, 96) * 2 - 1
    hint = torch.zeros(1, 3, 64, 96)
    hint[:, 0, 10:13, 20:23], hint[:, 1, 10:13, 20:23], hint[:, 2, 10:13, 20:23] = -0.2, 0.3, 1.0
    with torch.no_grad():
        assert torch.allclose(G0(L), G2(L, hint), atol=1e-5)
    p = _pool_hint(hint, torch.zeros(1, 1, 2, 3))  # /32: màu không bị pha loãng
    m = p[0, 2] > 0
    assert m.sum() == 1 and torch.allclose(p[0, 0][m], torch.tensor(-0.2)) and torch.allclose(p[0, 1][m], torch.tensor(0.3))


def test_clean_splits_filters_noise_and_bad_tags(tmp_path):
    import csv
    from vnc.labels import build_vn_clean_splits, has_bad_tag

    assert has_bad_tag("trung") and not has_bad_tag("viet_trung") and not has_bad_tag("co_linh_trung_quoc")
    assert has_bad_tag("cong_an_xanh_watermark") and has_bad_tag("cong_an_xoay_90_do")
    assert not has_bad_tag("chu_the_qua_nho", include_tiny=False)
    assert has_bad_tag("chu_the_qua_nho", include_tiny=True)

    meta_p = tmp_path / "vn_meta.csv"
    lab_p = tmp_path / "labels.csv"
    meta_rows = [
        {"path": "vn/ao/a1.jpg", "file": "a1.jpg", "category": "trang_phuc", "split": "train"},
        {"path": "vn/quan_phuc/q1.jpg", "file": "q1.jpg", "category": "quan_phuc", "split": "train"},
        {"path": "vn/quan_phuc/q2.jpg", "file": "q2.jpg", "category": "quan_phuc", "split": "train"},
        {"path": "vn/quan_phuc/q3.jpg", "file": "q3.jpg", "category": "quan_phuc", "split": "train"},
        {"path": "vn/quan_phuc/q4.jpg", "file": "q4.jpg", "category": "quan_phuc", "split": "train"},
        {"path": "vn/quan_phuc/q5.jpg", "file": "q5.png", "category": "quan_phuc", "split": "test"},
        {"path": "vn/quan_phuc/q6.jpg", "file": "q6.jpg", "category": "quan_phuc", "split": "test"},
    ]
    lab_rows = [
        {"file": "q1.jpg", "nhan": "bodoi_oliu", "ghi_chu": "viet_trung"},
        {"file": "q2.jpg", "nhan": "bodoi_oliu", "ghi_chu": "watermark_lon"},
        {"file": "q3.jpg", "nhan": "khong_phai", "ghi_chu": ""},
        {"file": "q4.jpg", "nhan": "bodoi_oliu", "ghi_chu": "chu_the_qua_nho"},
        {"file": "q5.png", "nhan": "bodoi_oliu", "ghi_chu": ""},
        {"file": "q6.jpg", "nhan": "nuoc_ngoai", "ghi_chu": ""},
    ]
    with open(meta_p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "file", "category", "split"])
        w.writeheader(); w.writerows(meta_rows)
    with open(lab_p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "nhan", "ghi_chu"])
        w.writeheader(); w.writerows(lab_rows)

    out = tmp_path / "splits"
    counts = build_vn_clean_splits(meta_p, lab_p, out)
    assert counts["vn_train_clean"] == 3  # a1, q1, q4 (q2 watermark & q3 khong_phai dropped)
    assert counts["vn_train_bodoi_oliu"] == 1  # only q1 (q4 tiny dropped from oversample set)
    assert counts["vn_test_bodoi_oliu"] == 1 and (out / "vn_test_bodoi_oliu.txt").read_text().strip() == "vn/quan_phuc/q5.jpg"
    assert counts["vn_test_clean"] == 1


def test_dataset_aug_and_keep_aspect(tmp_path):
    from PIL import Image

    Image.fromarray(_img(7, 300, 450)).save(tmp_path / "wide.jpg", quality=95)
    ds = ColorizationDataset(
        tmp_path, ["wide.jpg"], size=256, load_size=286, train=True,
        aug={"scale": [0.9, 1.2], "rotate": 6.0, "l_contrast": [0.94, 1.06], "l_shift": 0.05},
    )
    s = ds[0]
    assert s["L"].shape == (1, 256, 256) and s["L"].min() >= -1.0 and s["L"].max() <= 1.0
    vds = ColorizationDataset(tmp_path, ["wide.jpg"], size=256, train=False, keep_aspect=True, short=286)
    v = vds[0]
    _, h, w = v["L"].shape
    assert h % 32 == 0 and w % 32 == 0 and w > h


def test_masked_color_metrics_and_set_summary():
    from vnc.metrics import SetMetrics, per_image

    gt = np.full((64, 64, 3), [70, 95, 55], dtype=np.uint8)  # olive green
    gray = np.full((64, 64, 3), [80, 80, 80], dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=np.uint8)  # deliberately half-res to test resizing
    mask[8:24, 8:24] = 1
    m_perfect = per_image(gt, gt, mask=mask)
    assert m_perfect["mask_green_acc"] == 1.0 and m_perfect["mask_hue_acc"] == 1.0 and m_perfect["mask_de_ab"] < 1e-6
    m_gray = per_image(gray, gt, mask=mask)
    assert m_gray["mask_green_acc"] == 0.0 and m_gray["mask_de_ab"] > 10.0

    sm = SetMetrics(device="cpu", lpips_net=None, fid_kid=False)
    sm.add("a.jpg", gt, gt, mask=mask)
    sm.add("b.jpg", gray, gt, mask=None)  # mixed: one with mask, one without
    s = sm.summary(n_boot=50)
    assert s["mask_green_acc"]["mean"] == 1.0 and s["mask_green_acc"]["n"] == 1


def test_nafnet_restorer_and_two_stage_predictor(tmp_path):
    from vnc.models.pix2pix import build_generator
    from vnc.models.restorer import MultiScaleSobelLoss, NAFNetRestorer, charbonnier_loss
    from vnc.predictors import build_predictor

    R = NAFNetRestorer(width=16, enc_blks=(1, 1, 1, 1), mid_blks=1, dec_blks=(1, 1, 1, 1)).eval()
    x = torch.rand(1, 1, 73, 95) * 2 - 1  # kích thước lẻ không chia hết cho 16
    with torch.no_grad():
        y = R(x)
    assert y.shape == x.shape and torch.allclose(y, x, atol=1e-5)  # zero-init ending -> identity lúc khởi tạo
    assert charbonnier_loss(y, x).item() > 0 and MultiScaleSobelLoss()(y, x).item() == 0.0

    r_ckpt = tmp_path / "R_best.pt"
    torch.save({"R": R.state_dict(), "config": {"name": "r_test", "model": {"width": 16, "enc_blks": [1, 1, 1, 1], "mid_blks": 1, "dec_blks": [1, 1, 1, 1]}}}, r_ckpt)
    G_cfg = {"name": "g_test", "data": {"size": 64}, "model": {"netG": "resnet34_unet", "infer_mode": "eval"}}
    G = build_generator(G_cfg["model"], pretrained=False).eval()
    g_ckpt = tmp_path / "G_ema.pt"
    torch.save({"G": G.state_dict(), "config": G_cfg}, g_ckpt)

    rp = build_predictor(f"R_only=restorer:{r_ckpt}", device="cpu")
    ts = build_predictor(f"R+C=two_stage:{r_ckpt}::pix2pix:{g_ckpt}", device="cpu", resize="keep", short=64)
    L01 = np.full((73, 95), 0.5, dtype=np.float32)
    out_r, out_ts = rp.predict(L01), ts.predict(L01)
    assert out_r.shape == (73, 95, 3) and out_ts.shape == (73, 95, 3) and out_ts.dtype == np.uint8


def test_h3_attn_hints_zero_interference_after_training():
    from vnc.hints import sample_points
    from vnc.models.pix2pix import build_generator

    torch.manual_seed(0)
    G0 = build_generator({"netG": "resnet34_unet"}, pretrained=False).eval()
    G3 = build_generator({"netG": "resnet34_unet", "hints": "attn"}, pretrained=False)
    missing, unexpected = G3.load_state_dict(G0.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith("hint_") for k in missing)

    # Đóng băng base + giữ BN ở eval, chỉ train hint_*
    hint_params = []
    for name, p in G3.named_parameters():
        is_h = name.startswith("hint_")
        p.requires_grad_(is_h)
        if is_h:
            hint_params.append(p)
    G3.eval()
    for name, mod in G3.named_modules():
        if name.startswith("hint_"):
            mod.train()

    L = torch.rand(2, 1, 64, 96) * 2 - 1
    hint = torch.zeros(2, 3, 64, 96)
    # Ảnh 0: k=0 (không gợi ý); Ảnh 1: có 2 gợi ý xanh
    hint[1, 0, 10:15, 20:25], hint[1, 1, 10:15, 20:25], hint[1, 2, 10:15, 20:25] = -0.25, 0.35, 1.0
    hint[1, 0, 40:45, 60:65], hint[1, 1, 40:45, 60:65], hint[1, 2, 40:45, 60:65] = -0.20, 0.30, 1.0

    with torch.no_grad():
        base_out = G0(L)
        assert torch.allclose(G3(L, hint), base_out, atol=1e-5)  # zero-init ban đầu

    opt = torch.optim.Adam(hint_params, lr=1e-2)
    target = torch.full((2, 2, 64, 96), 0.4)
    for _ in range(3):
        opt.zero_grad()
        loss = (G3(L, hint) - target).abs().mean()
        loss.backward()
        opt.step()

    G3.eval()
    with torch.no_grad():
        out_mixed = G3(L, hint)
        out_zero = G3(L, None)
        # k=0 vẫn BẰNG TUYỆT ĐỐI G0 sau khi train!
        assert torch.allclose(out_zero, base_out, atol=1e-6)
        assert torch.allclose(out_mixed[0], base_out[0], atol=1e-6)
        # k>=1 đã thực sự thay đổi theo gợi ý!
        assert (out_mixed[1] - base_out[1]).abs().mean().item() > 1e-3

    # Kiểm tra mode="chroma" trong sample_points
    ab = np.zeros((2, 40, 60), np.float32)
    ab[0, :20, :30] = -0.3; ab[1, :20, :30] = 0.3
    pts = sample_points(ab, 10, np.random.default_rng(1), mode="chroma")
    assert len(pts) == 10


def test_h3b_spatial_gate_and_sparse_sampling():
    from vnc.hints import sample_k_train
    from vnc.models.pix2pix import build_generator

    rng = np.random.default_rng(42)
    ks = [sample_k_train(rng, p0=0.0, p=0.2, k_max=16, sparse_p=1.0) for _ in range(30)]
    assert all(1 <= k <= 3 for k in ks)

    torch.manual_seed(1)
    G0 = build_generator({"netG": "resnet34_unet"}, pretrained=False).eval()
    G3b = build_generator({"netG": "resnet34_unet", "hints": "attn_spatial"}, pretrained=False)
    missing, unexpected = G3b.load_state_dict(G0.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("hint_") for k in missing)
    assert G3b.hint_s3.spatial_gate and G3b.hint_ad0.spatial_gate

    L = torch.rand(1, 1, 64, 96) * 2 - 1
    hint = torch.zeros(1, 3, 64, 96)
    hint[0, 0, 10:15, 20:25], hint[0, 1, 10:15, 20:25], hint[0, 2, 10:15, 20:25] = -0.25, 0.35, 1.0
    G3b.eval()
    with torch.no_grad():
        assert torch.allclose(G3b(L, None), G0(L), atol=1e-6)
        assert torch.allclose(G3b(L, hint), G0(L), atol=1e-5)  # zero-init ban đầu


def test_historical_photo_pipeline_and_presets(tmp_path):
    from vnc.models.pix2pix import build_generator
    from vnc.models.restorer import NAFNetRestorer
    from vnc.pipeline import HistoricalPhotoPipeline, VN_COLOR_PRESETS, archival_tone_align, hex_to_ab_norm

    a, b = hex_to_ab_norm(VN_COLOR_PRESETS["Quân phục bộ đội (ô-liu)"])
    assert a < 0 and b > 0  # xanh ô-liu trong Lab
    # Ảnh bình thường (std thấp) không bị đụng; ảnh phim tương phản gắt (std ~ 0,40) được nén về ~0,215
    L_norm = np.full((32, 32), 0.5, np.float32); L_norm[:, :16] = 0.35
    assert archival_tone_align(L_norm) is L_norm
    L_harsh = np.zeros((32, 32), np.float32); L_harsh[:, 16:] = 1.0
    L_al = archival_tone_align(L_harsh)
    assert L_al is not L_harsh and abs(float(L_al.std()) - 0.215) < 0.02

    r_cfg = {"name": "r_demo", "model": {"width": 16, "enc_blks": [1, 1, 1, 1], "mid_blks": 1, "dec_blks": [1, 1, 1, 1]}}
    R = NAFNetRestorer(width=16, enc_blks=(1, 1, 1, 1), mid_blks=1, dec_blks=(1, 1, 1, 1)).eval()
    r_ckpt = tmp_path / "R_best.pt"
    torch.save({"R": R.state_dict(), "config": r_cfg}, r_ckpt)

    g_cfg = {"name": "g_demo", "data": {"size": 64}, "model": {"netG": "resnet34_unet", "infer_mode": "eval", "hints": "attn_spatial"}}
    G = build_generator(g_cfg["model"], pretrained=False).eval()
    g_ckpt = tmp_path / "G_h3b_ema.pt"
    torch.save({"G": G.state_dict(), "config": g_cfg}, g_ckpt)

    pipe = HistoricalPhotoPipeline(g_ckpt, r_ckpt, device="cpu", short=64)
    assert pipe.has_restorer and pipe.supports_hints
    img = _img(9, 80, 120)
    res0 = pipe.run(img, use_restore=True, hints=[])
    res1 = pipe.run(img, use_restore=False, hints=[{"x": 40, "y": 30, "hex": "#4D5F3C", "size": 7}])
    assert res0["colorized"].shape == (80, 120, 3) and res0["used_restore"] and res0["n_hints"] == 0
    assert res1["colorized"].shape == (80, 120, 3) and not res1["used_restore"] and res1["n_hints"] == 1
    assert res1["hint_overlay"].shape == (80, 120, 3)


def test_v4_clip_context_zero_init_and_h3b_compatibility(tmp_path):
    from vnc.models.pix2pix import build_generator, load_generator

    torch.manual_seed(11)
    G0 = build_generator({"netG": "resnet34_unet"}, pretrained=False).eval()
    v4_cfg = {"netG": "resnet34_unet", "self_attention": True, "clip_ctx": "stub"}
    Gv4 = build_generator(v4_cfg, pretrained=False)
    missing, unexpected = Gv4.load_state_dict(G0.state_dict(), strict=False)
    assert not unexpected
    assert any(k.startswith("clip_fuse_s4.") for k in missing)
    assert any(k.startswith("clip_fuse_b.") for k in missing)
    assert any(k.startswith("attn.") for k in missing)
    # Encoder CLIP đóng băng KHÔNG nằm trong state_dict của Gv4 (giữ checkpoint ~105 MB)
    assert not any("proj" in k and "clip" in k for k in Gv4.state_dict())

    L = torch.rand(1, 1, 64, 96) * 2 - 1
    Gv4.eval()
    with torch.no_grad():
        # Warm-start zero-init: bước 0 khớp tuyệt đối v3oliu2x ở mọi tỉ lệ khung hình
        assert torch.allclose(Gv4(L), G0(L), atol=1e-6)

    # Kiểm tra gradient chảy vào clip_fuse_* và attn khi đóng băng base
    new_params = [p for n, p in Gv4.named_parameters() if n.startswith(("clip_fuse_", "attn."))]
    for n, p in Gv4.named_parameters():
        p.requires_grad_(n.startswith(("clip_fuse_", "attn.")))
    opt = torch.optim.Adam(new_params, lr=1e-2)
    Gv4.train()
    for _ in range(2):
        opt.zero_grad()
        loss = (Gv4(L) - 0.3).abs().mean()
        loss.backward()
        opt.step()
    Gv4.eval()
    with torch.no_grad():
        y_v4 = Gv4(L)
        assert (y_v4 - G0(L)).abs().mean().item() > 1e-4

    # Lưu & nạp lại qua load_generator hoạt động nguyên vẹn
    ck_p = tmp_path / "G_v4_ema.pt"
    torch.save({"G": Gv4.state_dict(), "config": {"data": {"size": 64}, "model": v4_cfg}}, ck_p)
    G_loaded, _ = load_generator(ck_p, device="cpu")
    G_loaded.eval()
    with torch.no_grad():
        assert torch.allclose(G_loaded(L), y_v4, atol=1e-6)

    # Gắn tiếp Hint H3b lên trên v4: k=0 giữ nguyên 100% v4!
    v4h_cfg = {**v4_cfg, "hints": "attn_spatial"}
    Gv4h = build_generator(v4h_cfg, pretrained=False).eval()
    m2, u2 = Gv4h.load_state_dict(Gv4.state_dict(), strict=False)
    assert not u2 and all(k.startswith("hint_") for k in m2)
    hint = torch.zeros(1, 3, 64, 96)
    hint[0, 0, 12:18, 20:26], hint[0, 1, 12:18, 20:26], hint[0, 2, 12:18, 20:26] = -0.3, 0.3, 1.0
    with torch.no_grad():
        assert torch.allclose(Gv4h(L, None), y_v4, atol=1e-6)
        assert torch.allclose(Gv4h(L, hint), y_v4, atol=1e-5)
