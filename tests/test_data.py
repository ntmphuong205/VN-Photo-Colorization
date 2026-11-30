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
