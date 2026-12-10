"""Tải đúng 2 checkpoint triển khai (~140 MB) vào `checkpoints/` để chạy Demo Gradio / Docker.

Mặc định tải từ GitHub Release `demo-checkpoints-v1` của repo (không cần token Kaggle):

    python scripts/fetch_demo_checkpoints.py

- Nếu máy có `gh` (GitHub CLI) đã đăng nhập, script dùng `gh release download` (chạy được cả khi repo private).
- Nếu không, script tải thẳng qua HTTPS (chỉ được khi repo public); lỗi thì tải tay 2 file ở trang Releases.

Đường cũ, tải từ Kaggle output (cần token team):

    KAGGLE_CONFIG_DIR=~/.kaggle-team KAGGLE_API_TOKEN="$(cat ~/.kaggle-team/access_token)" \
        python scripts/fetch_demo_checkpoints.py --from-kaggle [--hint-kernel nguynthkimchi/vnc-v4-h3b]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import socket
import subprocess
import sys
import urllib.request
from pathlib import Path

GITHUB_REPO = "ntmphuong205/VN-Photo-Colorization"
RELEASE_TAG = "demo-checkpoints-v1"
RELEASE_FILES = {
    "R_best.pt": "d4c6689fcabcc0ee094966c6ba5ee907dd1bdc038a0d8ccc08d76d277b0c9610",
    "G_v4_h3b_ema.pt": "605635da85600b2807a35937a30a858425e7f6253131bf11b4812d3ad1f4e3ef",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_from_release(out: Path, repo: str, tag: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    page = f"https://github.com/{repo}/releases/tag/{tag}"
    todo = [n for n, d in RELEASE_FILES.items() if not ((out / n).exists() and sha256(out / n) == d)]
    for n in RELEASE_FILES:
        if n not in todo:
            print(f"Đã có {out / n} (đúng SHA-256), bỏ qua.")
    if not todo:
        return
    if shutil.which("gh"):
        cmd = ["gh", "release", "download", tag, "-R", repo, "-D", str(out), "--clobber"]
        for n in todo:
            cmd += ["-p", n]
        print("Tải bằng gh:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    else:
        for n in todo:
            url = f"https://github.com/{repo}/releases/download/{tag}/{n}"
            print(f"Tải {url} -> {out / n} ...", flush=True)
            try:
                with urllib.request.urlopen(url, timeout=120) as r, (out / n).open("wb") as f:
                    shutil.copyfileobj(r, f)
            except Exception as e:
                sys.exit(
                    f"Không tải được {n} ({e}).\n"
                    f"Repo private thì cài GitHub CLI và chạy `gh auth login`, rồi chạy lại script;\n"
                    f"hoặc mở {page} khi đã đăng nhập GitHub, tải tay 2 file .pt vào {out}/."
                )
    for n in todo:
        got = sha256(out / n)
        if got != RELEASE_FILES[n]:
            sys.exit(f"Sai SHA-256 cho {out / n}: {got} (mong đợi {RELEASE_FILES[n]}). Xoá file và tải lại.")
        print(f"Xong: {out / n} ({(out / n).stat().st_size / 1e6:.1f} MB, SHA-256 khớp)", flush=True)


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
    ap.add_argument("--repo", default=GITHUB_REPO)
    ap.add_argument("--tag", default=RELEASE_TAG)
    ap.add_argument("--from-kaggle", action="store_true", help="tải từ Kaggle output (cần token team)")
    ap.add_argument("--restorer-kernel", default="nguynthkimchi/vnc-stage-r-2x2")
    ap.add_argument("--restorer-file", default="runs/stage_r_nafnet/R_best.pt")
    ap.add_argument("--hint-kernel", default="nguynthkimchi/vnc-v4-h3b")
    ap.add_argument("--hint-file", default="runs/v4h3b_f1/G_ema.pt")
    a = ap.parse_args()

    if not a.from_kaggle:
        fetch_from_release(a.out, a.repo, a.tag)
        print("Hoàn tất! Chạy demo bằng: .venv/bin/python app_slider.py (hoặc app.py)")
        return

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
