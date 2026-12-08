"""Ứng dụng Demo Gradio – Phục hồi & Tô màu Ảnh Lịch sử Việt Nam (Stage R + Stage C + Hint H3).

Chạy cục bộ:
    python scripts/fetch_demo_checkpoints.py   # tải 2 checkpoint triển khai (~135 MB) vào checkpoints/
    python app.py                              # mở http://127.0.0.1:7860

Tuỳ chọn:
    python app.py --restorer checkpoints/R_best.pt --colorizer checkpoints/G_h3_ema.pt --port 7860
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from vnc.pipeline import HistoricalPhotoPipeline, VN_COLOR_PRESETS  # noqa: E402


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

    preset_names = list(VN_COLOR_PRESETS.keys())

    def _status(res: dict) -> str:
        r_tag = "Bật (Stage R NAFNet)" if res["used_restore"] else "Tắt"
        h_tag = f"{res['n_hints']} điểm gợi ý" if res["n_hints"] else "Tự động (0 điểm)"
        a_tag = " · **Cân bằng tương phản phim cũ**: Đã kích hoạt" if res.get("used_archival_align") else ""
        return (
            f"**Thiết bị**: `{pipe.device}` · **Phục hồi**: {r_tag} · **Tô màu**: {h_tag}{a_tag} · "
            f"**Thời gian**: `{res['elapsed_ms']:.0f} ms`"
        )

    def run_all(orig_img, hints, use_restore, archival_align, use_tta, short):
        if orig_img is None:
            return None, None, None, "Hãy tải lên một bức ảnh lịch sử đen trắng (hoặc ảnh màu muốn thử)."
        res = pipe.run(
            orig_img,
            use_restore=use_restore,
            hints=hints,
            short=int(short),
            archival_align=bool(archival_align),
            use_tta=bool(use_tta),
        )
        return res["hint_overlay"], res["colorized"], res["restored_gray"], _status(res)

    def on_upload(img, use_restore, archival_align, use_tta, short):
        if img is None:
            return None, [], None, None, None, "Chưa có ảnh đầu vào."
        overlay, col, rgray, st = run_all(img, [], use_restore, archival_align, use_tta, short)
        return img, [], overlay, col, rgray, st

    def on_select_point(orig_img, hints, color_hex, hint_size, use_restore, archival_align, use_tta, short, evt: gr.SelectData):
        if orig_img is None:
            return hints, None, None, None, "Hãy tải ảnh lên trước khi chấm gợi ý."
        if not pipe.supports_hints:
            overlay, col, rgray, st = run_all(orig_img, [], use_restore, archival_align, use_tta, short)
            return [], overlay, col, rgray, st + " *(Checkpoint hiện tại không hỗ trợ gợi ý màu)*"
        x, y = evt.index[0], evt.index[1]
        new_hints = list(hints or []) + [{"x": x, "y": y, "hex": color_hex, "size": int(hint_size)}]
        overlay, col, rgray, st = run_all(orig_img, new_hints, use_restore, archival_align, use_tta, short)
        return new_hints, overlay, col, rgray, st

    def on_undo(orig_img, hints, use_restore, archival_align, use_tta, short):
        new_hints = list(hints or [])[:-1]
        overlay, col, rgray, st = run_all(orig_img, new_hints, use_restore, archival_align, use_tta, short)
        return new_hints, overlay, col, rgray, st

    def on_clear(orig_img, use_restore, archival_align, use_tta, short):
        overlay, col, rgray, st = run_all(orig_img, [], use_restore, archival_align, use_tta, short)
        return [], overlay, col, rgray, st

    def pick_preset(name: str) -> str:
        return VN_COLOR_PRESETS.get(name, "#4D5F3C")

    with gr.Blocks(title="VN Historical Photo Restoration & Colorization") as demo:
        gr.Markdown(
            "# Phục hồi & Tô màu Ảnh Lịch sử Việt Nam\n"
            "**Kiến trúc 2 stage**: Stage R (`NAFNet` phục hồi vết xước, bụi, nhiễu hạt, phai sáng — không GAN) "
            "→ Stage C (`Adapted cGAN` ResNet34-UNet + `Hint H3` Cross-Attention giữ nguyên 100% chế độ tự động).\n\n"
            "**Cách dùng**: (1) Tải ảnh lên → xem kết quả tự động ngay; (2) Nếu muốn chỉnh màu quân phục/cờ, "
            "chọn màu mẫu bên dưới rồi **click trực tiếp lên ảnh ở khung \"Chấm gợi ý màu\"**."
        )

        orig_state = gr.State(value=None)
        hints_state = gr.State(value=[])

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

                gr.Markdown("### 2. Gợi ý màu tương tác (tuỳ chọn — 0 điểm = tự động)")
                with gr.Row():
                    dd_preset = gr.Dropdown(
                        choices=preset_names,
                        value=preset_names[0],
                        label="Bảng màu lịch sử VN",
                    )
                    cp_color = gr.ColorPicker(value=VN_COLOR_PRESETS[preset_names[0]], label="Màu chấm")
                sld_size = gr.Slider(3, 15, value=7, step=2, label="Cỡ ô gợi ý (px)")
                with gr.Row():
                    btn_undo = gr.Button("Hoàn tác 1 điểm (Undo)", variant="secondary")
                    btn_clear = gr.Button("Xóa hết gợi ý (Tự động)", variant="secondary")

                img_canvas = gr.Image(
                    label="Click trực tiếp lên ảnh này để chấm màu (vùng quân phục, mũ cối, cờ…)",
                    type="numpy",
                    interactive=False,
                )

            with gr.Column(scale=1):
                status_md = gr.Markdown("Sẵn sàng. Hãy tải lên một bức ảnh để bắt đầu.")
                out_color = gr.Image(label="Kết quả Phục hồi & Tô màu", type="numpy")
                out_restored = gr.Image(label="Trung gian: Kênh sáng sau Stage R", type="numpy")

        dd_preset.change(pick_preset, inputs=[dd_preset], outputs=[cp_color])
        inp_upload.change(
            on_upload,
            inputs=[inp_upload, chk_restore, chk_archival, chk_tta, sld_short],
            outputs=[orig_state, hints_state, img_canvas, out_color, out_restored, status_md],
        )
        for ctrl in (chk_restore, chk_archival, chk_tta, sld_short):
            ctrl.change(
                run_all,
                inputs=[orig_state, hints_state, chk_restore, chk_archival, chk_tta, sld_short],
                outputs=[img_canvas, out_color, out_restored, status_md],
            )
        img_canvas.select(
            on_select_point,
            inputs=[orig_state, hints_state, cp_color, sld_size, chk_restore, chk_archival, chk_tta, sld_short],
            outputs=[hints_state, img_canvas, out_color, out_restored, status_md],
        )
        btn_undo.click(
            on_undo,
            inputs=[orig_state, hints_state, chk_restore, chk_archival, chk_tta, sld_short],
            outputs=[hints_state, img_canvas, out_color, out_restored, status_md],
        )
        btn_clear.click(
            on_clear,
            inputs=[orig_state, chk_restore, chk_archival, chk_tta, sld_short],
            outputs=[hints_state, img_canvas, out_color, out_restored, status_md],
        )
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
        r_ckpt = find_default_checkpoint(["checkpoints/stage_r_nafnet_v2.pt", "checkpoints/R_best.pt", "checkpoints/R_ema.pt"])

    pipe = HistoricalPhotoPipeline(c_ckpt, r_ckpt, device=a.device, short=a.short)
    print(f"Loaded colorizer={c_ckpt} (hints={pipe.supports_hints}), restorer={r_ckpt}, device={pipe.device}")
    demo = build_demo(pipe)
    demo.launch(server_name=a.host, server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()
