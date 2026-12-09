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
    # Bước 2 cải tiến (06/12): Stage R (NAFNet phục hồi kênh L) + Stage C deg-aware + Bảng 2×2 (Trục B)
    "stage_r_2x2": {
        "title": "vnc-stage-r-2x2",
        "kernels": ["{user}/vnc-prepare-data", "{user}/vnc-prepare-vn", "{user}/vnc-a12-pix2pix",
                    "{user}/vnc-v3-clean"],
        "gpu": True,
        "internet": True,
        "body": "kaggle/kernels/stage_r_2x2.py",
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
