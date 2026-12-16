"""Ứng dụng Demo Gradio – Phục hồi & Tô màu Ảnh Lịch sử Việt Nam (Stage R + Stage C v4, tự động hoàn toàn).

Chạy cục bộ:
    python scripts/fetch_demo_checkpoints.py   # tải 2 checkpoint triển khai (~135 MB) vào checkpoints/
    python app.py                              # mở http://127.0.0.1:7860

Tuỳ chọn:
    python app.py --restorer checkpoints/R_best.pt --colorizer checkpoints/G_v4_h3b_ema.pt --port 7860
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from vnc.pipeline import HistoricalPhotoPipeline  # noqa: E402


def find_default_checkpoint(candidates: list[str]) -> Path | None:
    for rel in candidates:
        p = Path(rel)
        if not p.is_absolute():
            p = ROOT / p
        if p.exists():
            return p
    return None


def build_demo(pipe: HistoricalPhotoPipeline):
    import gradio as gr

    def _status(res: dict) -> str:
        r_tag = "Bật (Stage R NAFNet)" if res["used_restore"] else "Tắt"
        a_tag = " · **Cân bằng tương phản phim cũ**: Đã kích hoạt" if res.get("used_archival_align") else ""
        return (
            f"**Thiết bị**: `{pipe.device}` · **Phục hồi**: {r_tag} · **Tô màu**: Tự động{a_tag} · "
            f"**Thời gian**: `{res['elapsed_ms']:.0f} ms`"
        )

    def run_all(orig_img, use_restore, archival_align, use_tta, short):
        if orig_img is None:
            return None, None, "Hãy tải lên một bức ảnh lịch sử đen trắng (hoặc ảnh màu muốn thử)."
        res = pipe.run(
            orig_img,
            use_restore=use_restore,
            short=int(short),
            archival_align=bool(archival_align),
            use_tta=bool(use_tta),
        )
        return res["colorized"], res["restored_gray"], _status(res)

    with gr.Blocks(title="VN Historical Photo Restoration & Colorization") as demo:
        gr.Markdown(
            "# Phục hồi & Tô màu Ảnh Lịch sử Việt Nam\n"
            "**Kiến trúc 2 stage**: Stage R (`NAFNet` phục hồi vết xước, bụi, nhiễu hạt, phai sáng — không GAN) "
            "→ Stage C (`Adapted cGAN` ResNet34-UNet + ngữ cảnh CLIP + self-attention, tô màu tự động).\n\n"
            "**Cách dùng**: tải ảnh lên là có kết quả ngay."
        )

        with gr.Row():
            with gr.Column(scale=1):
                inp_upload = gr.Image(label="1. Tải ảnh đầu vào (đen trắng hoặc màu)", type="numpy")
                with gr.Row():
                    chk_restore = gr.Checkbox(
                        label="Bật Stage R (Phục hồi xước/bụi/phai)",
                        value=pipe.has_restorer,
                        interactive=pipe.has_restorer,
                    )
                    chk_archival = gr.Checkbox(
                        label="Chống nổ màu ảnh phim tương phản gắt",
                        value=True,
                    )
                    chk_tta = gr.Checkbox(
                        label="Lọc đều màu (Flip-TTA)",
                        value=True,
                    )
                sld_short = gr.Slider(256, 512, value=286, step=32, label="Cạnh ngắn suy luận (px)")

            with gr.Column(scale=1):
                status_md = gr.Markdown("Sẵn sàng. Hãy tải lên một bức ảnh để bắt đầu.")
                out_color = gr.Image(label="Kết quả Phục hồi & Tô màu", type="numpy")
                out_restored = gr.Image(label="Trung gian: Kênh sáng sau Stage R", type="numpy")

        inputs = [inp_upload, chk_restore, chk_archival, chk_tta, sld_short]
        for comp in inputs:
            comp.change(run_all, inputs=inputs, outputs=[out_color, out_restored, status_md])
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--colorizer", type=Path, default=None, help="Đường dẫn checkpoint Stage C (G_ema.pt)")
    ap.add_argument("--restorer", type=Path, default=None, help="Đường dẫn checkpoint Stage R (R_best.pt)")
    ap.add_argument("--device", default=os.environ.get("VNC_DEVICE", "auto"))
    ap.add_argument("--short", type=int, default=286)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()

    c_ckpt = a.colorizer or (Path(os.environ["VNC_COLORIZER"]) if os.environ.get("VNC_COLORIZER") else None)
    if c_ckpt is None:
        c_ckpt = find_default_checkpoint([
            "checkpoints/G_v4_h3b_ema.pt",
            "checkpoints/G_h3b_ema.pt",
            "checkpoints/G_h3_ema.pt",
            "checkpoints/G_v3_ema.pt",
        ])
    if c_ckpt is None or not c_ckpt.exists():
        sys.exit(
            "Không tìm thấy checkpoint Stage C trong checkpoints/.\n"
            "Chạy `python scripts/fetch_demo_checkpoints.py` hoặc truyền `--colorizer <path/to/G_ema.pt>`."
        )

    r_ckpt = a.restorer or (Path(os.environ["VNC_RESTORER"]) if os.environ.get("VNC_RESTORER") else None)
    if r_ckpt is None:
        r_ckpt = find_default_checkpoint(["checkpoints/R_best.pt", "checkpoints/R_ema.pt"])

    pipe = HistoricalPhotoPipeline(c_ckpt, r_ckpt, device=a.device, short=a.short)
    print(f"Loaded colorizer={c_ckpt}, restorer={r_ckpt}, device={pipe.device}")
    demo = build_demo(pipe)
    demo.launch(server_name=a.host, server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()
