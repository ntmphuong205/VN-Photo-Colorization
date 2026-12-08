"""Tải đúng 2 checkpoint triển khai (~140 MB) từ Kaggle output vào `checkpoints/` để chạy Demo Gradio / Docker.

    KAGGLE_CONFIG_DIR=~/.kaggle-team KAGGLE_API_TOKEN="$(cat ~/.kaggle-team/access_token)" \
        python scripts/fetch_demo_checkpoints.py [--hint-kernel nguynthkimchi/vnc-v4-h3b]
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
import urllib.request
from pathlib import Path


def download_from_kernel(kc, user: str, slug: str, target_file: str, dst: Path):
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

    tok = None
    while True:
        req = ApiListKernelSessionOutputRequest()
        req.user_name = user
        req.kernel_slug = slug
        req.page_size = 200
        if tok:
            req.page_token = tok
        resp = kc.kernels.kernels_api_client.list_kernel_session_output(req)
        for f in getattr(resp, "files", []) or []:
            if f.file_name == target_file:
                dst.parent.mkdir(parents=True, exist_ok=True)
                print(f"Tải {user}/{slug}:{target_file} -> {dst} ...", flush=True)
                with urllib.request.urlopen(f.url, timeout=120) as r:
                    dst.write_bytes(r.read())
                print(f"Xong: {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
                return
        tok = getattr(resp, "next_page_token", None)
        if not tok:
            break
    raise FileNotFoundError(f"Không thấy {target_file} trong {user}/{slug}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("checkpoints"))
    ap.add_argument("--restorer-kernel", default="nguynthkimchi/vnc-stage-r-2x2")
    ap.add_argument("--restorer-file", default="runs/stage_r_nafnet/R_best.pt")
    ap.add_argument("--hint-kernel", default="nguynthkimchi/vnc-v4-h3b")
    ap.add_argument("--hint-file", default="runs/v4h3b_f1/G_ema.pt")
    a = ap.parse_args()

    # Ưu tiên IPv4 để tránh lỗi treo SSL handshake trên một số mạng VN
    _orig_gai = socket.getaddrinfo
    def _ipv4_gai(*args, **kwargs):
        res = _orig_gai(*args, **kwargs)
        v4 = [r for r in res if r[0] == socket.AF_INET]
        return v4 or res
    socket.getaddrinfo = _ipv4_gai

    # Tránh thư mục ./kaggle trong repo che gói pip `kaggle`
    sys.path = [p for p in sys.path if p not in ("", str(Path.cwd()))]
    try:
        import urllib3.util.connection as uconn
        uconn.allowed_gai_family = lambda: socket.AF_INET
    except Exception:
        pass
    from kaggle.api.kaggle_api_extended import KaggleApi

    if not os.environ.get("KAGGLE_API_TOKEN"):
        tok_file = Path.home() / ".kaggle-team" / "access_token"
        if tok_file.exists():
            os.environ["KAGGLE_CONFIG_DIR"] = str(tok_file.parent)
            os.environ["KAGGLE_API_TOKEN"] = tok_file.read_text().strip()

    api = KaggleApi()
    api.authenticate()
    r_user, r_slug = a.restorer_kernel.split("/", 1)
    h_user, h_slug = a.hint_kernel.split("/", 1)
    with api.build_kaggle_client() as kc:
        download_from_kernel(kc, r_user, r_slug, a.restorer_file, a.out / "R_best.pt")
        if "v4" in a.hint_file or "v4" in h_slug:
            h_name = "G_v4_h3b_ema.pt"
        elif "h3b" in a.hint_file or "r3b" in h_slug:
            h_name = "G_h3b_ema.pt"
        else:
            h_name = "G_h3_ema.pt"
        download_from_kernel(kc, h_user, h_slug, a.hint_file, a.out / h_name)
    print("Hoàn tất! Chạy demo bằng: .venv/bin/python app_slider.py (hoặc app.py)")


if __name__ == "__main__":
    main()
