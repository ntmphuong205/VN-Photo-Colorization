"""Đóng gói code thành một Kaggle kernel (script) tự chứa.

Kaggle kernel chỉ nhận một file code, nên script này nhúng `src/` + `scripts/`
(zip, base64) vào file kernel; khi chạy, kernel giải nén ra /kaggle/working/code
rồi gọi các script như ở local.

    python kaggle/build_kernel.py prepare_data --user <kaggle-username>
    kaggle kernels push -p kaggle/build/prepare_data
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

KERNELS = {
    "prepare_data": {
        "title": "vnc-prepare-data",
        "datasets": ["awsaf49/coco-2017-dataset", "rhythmgc/vietnamfilmframe"],
        "gpu": False,
        "body": "kaggle/kernels/prepare_data.py",
    },
    # Ảnh màu VN do nhóm thu thập (decision 0010), dataset của thành viên đã share cho tài khoản team
    "prepare_vn": {
        "title": "vnc-prepare-vn",
        "datasets": ["hienminhpham/vnc-vn-color-raw"],
        "gpu": False,
        "body": "kaggle/kernels/prepare_vn.py",
    },
    "data_summary": {
        "title": "vnc-data-summary",
        "datasets": [],
        "kernels": ["{user}/vnc-prepare-data"],
        "gpu": False,
        "body": "kaggle/kernels/data_summary.py",
    },
    "bench_baseline": {
        "title": "vnc-bench-baseline",
        "datasets": [],
        "kernels": ["{user}/vnc-prepare-data"],
        "gpu": True,
        "internet": True,
        "body": "kaggle/kernels/bench_baseline.py",
    },
    # Đo tốc độ train A0 trên T4 (3000 iteration) để chốt số epoch
    "a0_timing": {
        "title": "vnc-a0-timing",
        "kernels": ["{user}/vnc-prepare-data"],
        "gpu": True,
        "body": "kaggle/kernels/train_pix2pix.py",
        "subs": {
            "__RUNS__": [{"name": "a0_timing", "config": "configs/a0_pix2pix.yaml", "seed": 1,
                          "extra": ["--max-iters", "3000"]}],
            "__BENCH__": False,
        },
    },
    # Đo tốc độ A1 (ResNet34, batch 16) và A4 (đủ cải tiến) trên T4
    "a14_timing": {
        "title": "vnc-a14-timing",
        "kernels": ["{user}/vnc-prepare-data"],
        "gpu": True,
        "internet": True,  # tải trọng số ResNet34 / VGG16-BN từ torchvision
        "body": "kaggle/kernels/train_pix2pix.py",
        "subs": {
            "__RUNS__": [{"name": f"{n}_timing", "config": f"configs/{n}.yaml", "seed": 1,
                          "extra": ["--max-iters", "400"]} for n in ("a1_resnet34", "a4_spectral_norm")],
            "__BENCH__": False,
        },
    },
    # A1–A4 (tài khoản team): 2 kernel song song, mỗi kernel 2 run + benchmark (decision 0004)
    **{f"a{x}{y}": {
        "title": f"vnc-a{x}{y}-pix2pix",
        "kernels": ["{user}/vnc-prepare-data"],
        "gpu": True,
        "internet": True,
        "body": "kaggle/kernels/train_pix2pix.py",
        "subs": {
            "__RUNS__": [{"name": f"{c}_s1", "config": f"configs/{c}.yaml", "seed": 1} for c in cfgs],
            "__BENCH__": True,
        },
    } for (x, y, cfgs) in [(1, 2, ("a1_resnet34", "a2_perceptual")),
                           (3, 4, ("a3_colorfulness", "a4_spectral_norm"))]},
    # Decision 0006: seed 2 cho 2 ứng viên + tách confound spectral norm (tài khoản team)
    "seed2": {
        "title": "vnc-seed2-pix2pix",
        "kernels": ["{user}/vnc-prepare-data"],
        "gpu": True,
        "internet": True,
        "body": "kaggle/kernels/train_pix2pix.py",
        "subs": {
            "__RUNS__": [{"name": f"{c}_s2", "config": f"configs/{c}.yaml", "seed": 2}
                         for c in ("a2_perceptual", "a4_spectral_norm")],
            "__BENCH__": True,
        },
    },
    "a2sn": {
        "title": "vnc-a2sn-pix2pix",
        "kernels": ["{user}/vnc-prepare-data"],
        "gpu": True,
        "internet": True,
        "body": "kaggle/kernels/train_pix2pix.py",
        "subs": {
            "__RUNS__": [{"name": "a2_sn_s1", "config": "configs/a2_sn.yaml", "seed": 1}],
            "__BENCH__": True,
        },
    },
    # Decision 0008: fine-tune A2 s1 trên ViCoW, 4 fold LOFO (tài khoản team)
    "ftvn_a2": {
        "title": "vnc-ftvn-a2",
        "kernels": ["{user}/vnc-prepare-data", "{user}/vnc-a12-pix2pix"],
        "gpu": True,
        "internet": True,
        "body": "kaggle/kernels/finetune_vn.py",
        "subs": {"__INIT_RUN__": "a2_perceptual_s1", "__CONFIG__": "configs/ft_vn_a2.yaml",
                 "__FOLDS__": [0, 1, 2, 3], "__TAG__": "ftvn_a2"},
    },
    # Decision 0011: A2-VN v2 = ViCoW fold + ảnh VN nhóm thu thập + trộn COCO (tài khoản team)
    "ftvn_a2_mix": {
        "title": "vnc-ftvn-a2-mix",
        "kernels": ["{user}/vnc-prepare-data", "{user}/vnc-prepare-vn", "{user}/vnc-a12-pix2pix",
                    "{user}/vnc-ftvn-a2"],
        "gpu": True,
        "internet": True,
        "body": "kaggle/kernels/finetune_vn_mix.py",
        "subs": {"__INIT_RUN__": "a2_perceptual_s1", "__CONFIG__": "configs/ft_vn_a2_mix.yaml",
                 "__FOLDS__": [0, 1, 2, 3], "__TAG__": "ftvn_a2mix", "__PREV_TAG__": "ftvn_a2"},
    },
    # Decision 0012: sửa màu đồ vật – vòng 1, 1 fold (video2): C1 L1 cân bằng lại, C2 head phân loại ab
    "colorfix_r1": {
        "title": "vnc-colorfix-r1",
        "kernels": ["{user}/vnc-prepare-data", "{user}/vnc-prepare-vn", "{user}/vnc-a12-pix2pix",
                    "{user}/vnc-ftvn-a2-mix"],
        "gpu": True,
        "internet": True,
        "body": "kaggle/kernels/finetune_variants.py",
        "subs": {"__INIT_RUN__": "a2_perceptual_s1",
                 "__VARIANTS__": [{"tag": "c1rebal", "config": "configs/ft_vn_a2_rebal.yaml"},
                                  {"tag": "c2cls", "config": "configs/ft_vn_a2_cls.yaml"}],
                 "__FOLDS__": [1],
                 "__BASELINES__": [{"label": "a2", "run": "a2_perceptual_s1", "file": "G_final.pt"},
                                   {"label": "v2_f1_best", "run": "ftvn_a2mix_f1", "file": "G_best.pt"}],
                 "__BENCH_ARGS__": [], "__HINT_BENCH__": []},
    },
    # Vòng 2: C2 + oversample quân phục (×3, ×6) + COCO 30%; so với v2 và C2 final (vòng 1)
    "colorfix_r2": {
        "title": "vnc-colorfix-r2",
        "kernels": ["{user}/vnc-prepare-data", "{user}/vnc-prepare-vn", "{user}/vnc-a12-pix2pix",
                    "{user}/vnc-ftvn-a2-mix", "{user}/vnc-colorfix-r1"],
        "gpu": True,
        "internet": True,
        "body": "kaggle/kernels/finetune_variants.py",
        "subs": {"__INIT_RUN__": "a2_perceptual_s1",
                 "__VARIANTS__": [{"tag": "c3qp3", "config": "configs/ft_vn_a2_cls_qp3.yaml"},
                                  {"tag": "c4qp6", "config": "configs/ft_vn_a2_cls_qp6.yaml"}],
                 "__FOLDS__": [1],
                 "__BASELINES__": [{"label": "v2_f1_best", "run": "ftvn_a2mix_f1", "file": "G_best.pt"},
                                   {"label": "c2cls_f1_final", "run": "c2cls_f1", "file": "G_final.pt"}],
                 "__BENCH_ARGS__": [], "__HINT_BENCH__": []},
    },
    # Vòng 3: head phân loại KHÔNG GAN (C5) và + oversample quân phục (C6); so với v2 và C2 final
    "colorfix_r3": {
        "title": "vnc-colorfix-r3",
        "kernels": ["{user}/vnc-prepare-data", "{user}/vnc-prepare-vn", "{user}/vnc-a12-pix2pix",
                    "{user}/vnc-ftvn-a2-mix", "{user}/vnc-colorfix-r1"],
        "gpu": True,
        "internet": True,
        "body": "kaggle/kernels/finetune_variants.py",
        "subs": {"__INIT_RUN__": "a2_perceptual_s1",
                 "__VARIANTS__": [{"tag": "c5nogan", "config": "configs/ft_vn_a2_cls_nogan.yaml"},
                                  {"tag": "c6nogan_qp3", "config": "configs/ft_vn_a2_cls_nogan_qp3.yaml"}],
                 "__FOLDS__": [1],
                 "__BASELINES__": [{"label": "v2_f1_best", "run": "ftvn_a2mix_f1", "file": "G_best.pt"},
                                   {"label": "c2cls_f1_final", "run": "c2cls_f1", "file": "G_final.pt"}],
                 "__BENCH_ARGS__": [], "__HINT_BENCH__": []},
    },
    # Decision 0013: chấm lại (không train) – suy luận ép vuông vs giữ tỉ lệ; quét T giải mã của head phân loại
    "rebench_r1": {
        "title": "vnc-rebench-r1",
        "kernels": ["{user}/vnc-prepare-data", "{user}/vnc-prepare-vn", "{user}/vnc-a12-pix2pix",
                    "{user}/vnc-ftvn-a2-mix", "{user}/vnc-colorfix-r1", "{user}/vnc-colorfix-r3"],
        "gpu": True,
        "internet": True,
        "body": "kaggle/kernels/bench_models.py",
        "subs": {
            "__MODELS__": [
                {"label": "a2", "run": "a2_perceptual_s1", "file": "G_final.pt"},
                {"label": "v2_f1", "run": "ftvn_a2mix_f1", "file": "G_best.pt"},
                {"label": "c2_f1", "run": "c2cls_f1", "file": "G_final.pt"},
                {"label": "c2_f1_T0.2", "run": "c2cls_f1", "file": "G_final.pt", "T": 0.2},
                {"label": "c5_f1", "run": "c5nogan_f1", "file": "G_final.pt"},
                {"label": "c5_f1_T0.2", "run": "c5nogan_f1", "file": "G_final.pt", "T": 0.2},
                {"label": "c5_f1_T0.1", "run": "c5nogan_f1", "file": "G_final.pt", "T": 0.1},
            ],
            "__SETS__": ["vicow_video2", "vn_test"] + [f"vn_test_{c}" for c in
                        ["quan_phuc", "do_vat_xua", "trang_phuc", "nong_thon", "pho_kien_truc", "con_nguoi",
                         "co_bieu_tuong"]],
            "__MODES__": [{"tag": "square", "resize": "square"},
                          {"tag": "keep286", "resize": "keep", "short": 286}],
            "__COCO__": ["c2_f1_T0.2", "c5_f1_T0.2", "c5_f1_T0.1"],
        },
    },
    # Decision 0014: tô màu có gợi ý (H1) trên fold video2; chấm giữ tỉ lệ; 0 gợi ý so với v2, k gợi ý
    "hint_r1": {
        "title": "vnc-hint-r1",
        "kernels": ["{user}/vnc-prepare-data", "{user}/vnc-prepare-vn", "{user}/vnc-a12-pix2pix",
                    "{user}/vnc-ftvn-a2-mix", "{user}/vnc-colorfix-r1"],
        "gpu": True,
        "internet": True,
        "body": "kaggle/kernels/finetune_variants.py",
        "subs": {"__INIT_RUN__": "a2_perceptual_s1",
                 "__VARIANTS__": [{"tag": "h1hint", "config": "configs/ft_vn_a2_hint.yaml"}],
                 "__FOLDS__": [1],
                 "__BASELINES__": [{"label": "v2_f1_best", "run": "ftvn_a2mix_f1", "file": "G_best.pt"},
                                   {"label": "c2cls_f1_final", "run": "c2cls_f1", "file": "G_final.pt"}],
                 "__BENCH_ARGS__": ["--resize", "keep", "--short", 286],
                 "__HINT_BENCH__": [
                     {"hints": k, "mode": "uniform", "sets": ["vn_test", "vn_test_quan_phuc", "vicow_video2"]}
                     for k in (1, 3, 10)] + [
                     {"hints": k, "mode": "green", "sets": ["vn_test_quan_phuc", "vn_test_trang_phuc"]}
                     for k in (1, 3)]},
    },
    # H2 (0014): gợi ý vào encoder sâu, không có đường tắt ở decoder
    "hint_r2": {
        "title": "vnc-hint-r2",
        "kernels": ["{user}/vnc-prepare-data", "{user}/vnc-prepare-vn", "{user}/vnc-a12-pix2pix"],
        "gpu": True,
        "internet": True,
        "body": "kaggle/kernels/finetune_variants.py",
        "subs": {"__INIT_RUN__": "a2_perceptual_s1",
                 "__VARIANTS__": [{"tag": "h2deep", "config": "configs/ft_vn_a2_hint_deep.yaml"}],
                 "__FOLDS__": [1],
                 "__BASELINES__": [],
                 "__BENCH_ARGS__": ["--resize", "keep", "--short", 286],
                 "__HINT_BENCH__": [
                     {"hints": k, "mode": "uniform", "sets": ["vn_test", "vn_test_quan_phuc", "vicow_video2"]}
                     for k in (1, 3, 10)] + [
                     {"hints": k, "mode": "green", "sets": ["vn_test_quan_phuc", "vn_test_trang_phuc"]}
                     for k in (1, 3)]},
    },
    # Bước 1 cải tiến (05/12): dữ liệu VN sạch v2 + EMA + G_best hue_dcf + aug nhẹ + benchmark mask bodoi_oliu
    "v3_clean": {
        "title": "vnc-v3-clean",
        "kernels": ["{user}/vnc-prepare-data", "{user}/vnc-prepare-vn", "{user}/vnc-a12-pix2pix",
                    "{user}/vnc-ftvn-a2-mix", "{user}/vnc-hint-r1"],
        "gpu": True,
        "internet": True,
        "body": "kaggle/kernels/finetune_variants.py",
        "subs": {"__INIT_RUN__": "a2_perceptual_s1",
                 "__VARIANTS__": [{"tag": "v3clean", "config": "configs/ft_vn_a2_v3_clean.yaml"},
                                  {"tag": "v3oliu2x", "config": "configs/ft_vn_a2_v3_oliu2x.yaml"}],
                 "__FOLDS__": [1],
                 "__BASELINES__": [{"label": "a2", "run": "a2_perceptual_s1", "file": "G_final.pt"},
                                   {"label": "v2_f1_best", "run": "ftvn_a2mix_f1", "file": "G_best.pt"},
                                   {"label": "h1_f1_final", "run": "h1hint_f1", "file": "G_final.pt"}],
                 "__BENCH_ARGS__": ["--resize", "keep", "--short", 286],
                 "__HINT_BENCH__": []},
    },
    # Bước 2 cải tiến (06/12): Stage R (NAFNet phục hồi kênh L) + Stage C deg-aware + Bảng 2×2 (Trục B)
    "stage_r_2x2": {
        "title": "vnc-stage-r-2x2",
        "kernels": ["{user}/vnc-prepare-data", "{user}/vnc-prepare-vn", "{user}/vnc-a12-pix2pix",
                    "{user}/vnc-v3-clean"],
        "gpu": True,
        "internet": True,
        "body": "kaggle/kernels/stage_r_2x2.py",
    },
    # Cải tiến (07/12): degradation v2 – vân giấy + halftone + watermark (từ quan sát demo ảnh thật)
    "stage_r_v2": {
        "title": "vnc-stage-r-v2",
        "kernels": ["{user}/vnc-prepare-data", "{user}/vnc-prepare-vn", "{user}/vnc-a12-pix2pix",
                    "{user}/vnc-v3-clean", "{user}/vnc-stage-r-2x2"],
        "gpu": True,
        "internet": True,
        "body": "kaggle/kernels/stage_r_v2.py",
    },
    # Bước 3 cải tiến (06/12): Hint H3 – Zero-interference Semantic Cross-Attention + Null token + FiLM trên nền v3oliu2x_f1_ema
    "hint_r3": {
        "title": "vnc-hint-r3",
        "kernels": ["{user}/vnc-prepare-data", "{user}/vnc-prepare-vn", "{user}/vnc-v3-clean"],
        "gpu": True,
        "internet": True,
        "body": "kaggle/kernels/finetune_variants.py",
        "subs": {"__INIT_RUN__": "v3oliu2x_f1",
                 "__INIT_FILES__": ["G_ema.pt", "G_final.pt"],
                 "__VARIANTS__": [{"tag": "h3attn", "config": "configs/ft_vn_a2_h3_attn.yaml"}],
                 "__FOLDS__": [1],
                 "__BASELINES__": [{"label": "v3oliu2x_ema", "run": "v3oliu2x_f1", "file": "G_ema.pt"}],
                 "__BENCH_ARGS__": ["--resize", "keep", "--short", 286],
                 "__HINT_BENCH__": [
                     {"hints": k, "mode": "uniform", "sets": ["vn_test_clean", "vn_test_bodoi_oliu", "vicow_video2"]}
                     for k in (1, 3, 10)] + [
                     {"hints": k, "mode": "green", "sets": ["vn_test_bodoi_oliu", "vn_test_quan_phuc_clean", "vn_test_trang_phuc"]}
                     for k in (1, 3)]},
    },
    # Bước 3b cải tiến (07/12): Hint H3b – Spatially-gated Cross-Attention + unhinted anchor (sửa nhạt da mặt/cờ đỏ ở H3)
    "hint_r3b": {
        "title": "vnc-hint-r3b",
        "kernels": ["{user}/vnc-prepare-data", "{user}/vnc-prepare-vn", "{user}/vnc-v3-clean"],
        "gpu": True,
        "internet": True,
        "body": "kaggle/kernels/finetune_variants.py",
        "subs": {"__INIT_RUN__": "v3oliu2x_f1",
                 "__INIT_FILES__": ["G_ema.pt", "G_final.pt"],
                 "__VARIANTS__": [{"tag": "h3b", "config": "configs/ft_vn_a2_h3b_spatial.yaml"}],
                 "__FOLDS__": [1],
                 "__BASELINES__": [{"label": "v3oliu2x_ema", "run": "v3oliu2x_f1", "file": "G_ema.pt"}],
                 "__BENCH_ARGS__": ["--resize", "keep", "--short", 286],
                 "__HINT_BENCH__": [
                     {"hints": k, "mode": "uniform", "sets": ["vn_test_clean", "vn_test_bodoi_oliu", "vicow_video2"]}
                     for k in (1, 3, 10)] + [
                     {"hints": k, "mode": "green", "sets": ["vn_test_bodoi_oliu", "vn_test_quan_phuc_clean", "vn_test_trang_phuc"]}
                     for k in (1, 3)]},
    },
    # Bước 4 cải tiến (06/12): DDColor-VN (fine-tune ddcolor_paper_tiny trên cùng tập sạch để so công bằng)
    "ddcolor_vn": {
        "title": "vnc-ddcolor-vn",
        "kernels": ["{user}/vnc-prepare-data", "{user}/vnc-prepare-vn", "{user}/vnc-v3-clean"],
        "gpu": True,
        "internet": True,
        "body": "kaggle/kernels/finetune_ddcolor_vn.py",
    },
    # Bước 5a (07/12): A2-VN v4 – VLM CLIP ViT-B/16 Semantic Context Fusion + Self-Attention trên nền v3oliu2x
    "v4_clip": {
        "title": "vnc-v4-clip",
        "kernels": ["{user}/vnc-prepare-data", "{user}/vnc-prepare-vn", "{user}/vnc-v3-clean"],
        "gpu": True,
        "internet": True,
        "body": "kaggle/kernels/finetune_variants.py",
        "subs": {"__INIT_RUN__": "v3oliu2x_f1",
                 "__INIT_FILES__": ["ckpt_last.pt", "G_ema.pt", "G_final.pt"],
                 "__VARIANTS__": [{"tag": "v4clip", "config": "configs/ft_vn_a2_v4_clip.yaml"}],
                 "__FOLDS__": [1],
                 "__BASELINES__": [{"label": "v3oliu2x_ema", "run": "v3oliu2x_f1", "file": "G_ema.pt"}],
                 "__BENCH_ARGS__": ["--resize", "keep", "--short", 286],
                 "__HINT_BENCH__": []},
    },
    # Bước 5b (07/12): Hint H3b (attn_spatial + anchor) gắn trực tiếp trên nền v4_clip tốt nhất
    "v4_h3b": {
        "title": "vnc-v4-h3b",
        "kernels": ["{user}/vnc-prepare-data", "{user}/vnc-prepare-vn", "{user}/vnc-v4-clip"],
        "gpu": True,
        "internet": True,
        "body": "kaggle/kernels/finetune_variants.py",
        "subs": {"__INIT_RUN__": "v4clip_f1",
                 "__INIT_FILES__": ["G_ema.pt", "G_final.pt"],
                 "__VARIANTS__": [{"tag": "v4h3b", "config": "configs/ft_vn_a2_v4_h3b.yaml"}],
                 "__FOLDS__": [1],
                 "__BASELINES__": [{"label": "v4clip_ema", "run": "v4clip_f1", "file": "G_ema.pt"}],
                 "__BENCH_ARGS__": ["--resize", "keep", "--short", 286],
                 "__HINT_BENCH__": [
                     {"hints": k, "mode": "uniform", "sets": ["vn_test_clean", "vn_test_bodoi_oliu", "vicow_video2"]}
                     for k in (1, 3, 10)] + [
                     {"hints": k, "mode": "green", "sets": ["vn_test_bodoi_oliu", "vn_test_quan_phuc_clean", "vn_test_trang_phuc"]}
                     for k in (1, 3)]},
    },
    # A0: pix2pix gốc, 2 seed tuần tự + benchmark (specs/decisions/0004)
    "a0": {
        "title": "vnc-a0-pix2pix",
        "kernels": ["{user}/vnc-prepare-data"],
        "gpu": True,
        "internet": True,  # pip install lpips/torch-fidelity cho benchmark
        "body": "kaggle/kernels/train_pix2pix.py",
        "subs": {
            "__RUNS__": [{"name": f"a0_s{s}", "config": "configs/a0_pix2pix.yaml", "seed": s}
                         for s in (1, 2)],
            "__BENCH__": True,
        },
    },
}


def bundle() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for d in ("src", "scripts", "configs", "data/labels"):
            base = ROOT / d
            if not base.exists():
                continue
            for p in sorted(base.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    if d == "data/labels" and p.suffix not in (".csv", ".npz"):
                        continue
                    z.write(p, p.relative_to(ROOT))
    return base64.b64encode(buf.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kernel", choices=sorted(KERNELS))
    ap.add_argument("--user", required=True, help="Kaggle username sở hữu kernel sẽ đẩy lên")
    ap.add_argument("--source-user", default=None,
                    help="Kaggle username sở hữu các kernel input (mặc định = --user; dùng khi chạy trên acc khác đã được share)")
    ap.add_argument("--machine-shape", default=None,
                    help="Ép loại GPU (vd NvidiaTeslaT4); mặc định bỏ trống để Kaggle cấp GPU nhanh hơn")
    a = ap.parse_args()
    src_user = a.source_user or a.user
    k = KERNELS[a.kernel]

    out = ROOT / "kaggle" / "build" / a.kernel
    out.mkdir(parents=True, exist_ok=True)
    header = (
        "# AUTO-GENERATED bởi kaggle/build_kernel.py – đừng sửa tay\n"
        "import base64, io, sys, zipfile\n"
        f"_CODE = '{bundle()}'\n"
        "zipfile.ZipFile(io.BytesIO(base64.b64decode(_CODE))).extractall('/kaggle/working/code')\n"
        "sys.path.insert(0, '/kaggle/working/code/src')\n\n"
    )
    body = (ROOT / k["body"]).read_text()
    subs = dict(k.get("subs", {}))
    if "__INIT_FILES__" in body and "__INIT_FILES__" not in subs:
        subs["__INIT_FILES__"] = ["ckpt_last.pt", "G_final.pt"]
    for token, val in subs.items():
        body = body.replace(token, repr(val))
    (out / "kernel.py").write_text(header + body)
    meta = {
        "id": f"{a.user}/{k['title']}",
        "title": k["title"],
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": k["gpu"],
        **({"machine_shape": a.machine_shape} if (k["gpu"] and a.machine_shape) else {}),
        "enable_internet": k.get("internet", False),
        "dataset_sources": k.get("datasets", []),
        "competition_sources": [],
        "kernel_sources": [s.format(user=src_user) for s in k.get("kernels", [])],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"Đã tạo {out}. Đẩy lên bằng: kaggle kernels push -p {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
