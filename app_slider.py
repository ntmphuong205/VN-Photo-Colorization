"""Gradio demo – Vietnamese historical photo restoration & colorization (Stage R + Stage C v4, fully automatic).

Run locally:
    .venv/bin/python scripts/fetch_demo_checkpoints.py   # download the 2 deployment checkpoints (~135 MB) into checkpoints/
    .venv/bin/python app_slider.py             # open http://127.0.0.1:7860

Options:
    .venv/bin/python app_slider.py --restorer checkpoints/R_best.pt --colorizer checkpoints/G_v4_h3b_ema.pt --port 7860
"""
import argparse
import base64
import html
import io
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from vnc.pipeline import HistoricalPhotoPipeline  # noqa: E402

SLIDER_MAX_SIDE = 1600  # images shown in the before/after slider are downscaled to this for speed


def find_default_checkpoint(candidates: list[str]) -> Path | None:
    for rel in candidates:
        p = Path(rel)
        if not p.is_absolute():
            p = ROOT / p
        if p.exists():
            return p
    return None


# --------------------------------------------------------------------------- before / after slider
def _to_data_url(img: np.ndarray) -> str:
    from PIL import Image

    im = Image.fromarray(np.ascontiguousarray(img.astype(np.uint8)))
    if max(im.size) > SLIDER_MAX_SIDE:
        im.thumbnail((SLIDER_MAX_SIDE, SLIDER_MAX_SIDE), Image.LANCZOS)
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=92, subsampling=0)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def compare_html(before: np.ndarray | None, after: np.ndarray | None, caption: str = "") -> str:
    """Overlaid before/after images with a draggable divider (pure HTML/CSS + an invisible range input)."""
    if before is None or after is None:
        return (
            '<div class="ba-empty"><div class="ba-empty-icon">◐</div>'
            "<p><b>Upload a black-and-white photo</b></p>"
            "<p>The original and the colorized result will appear here, overlaid.<br>"
            "Drag the handle left and right to compare them.</p></div>"
        )
    h, w = after.shape[:2]
    cap = f'<p class="ba-caption">{html.escape(caption)}</p>' if caption else ""
    # The range input covers the whole frame (opacity 0): dragging anywhere, touch and arrow keys all move --pos.
    return f"""
<figure class="ba-figure">
  <div class="ba-frame" style="--pos:50%; aspect-ratio:{w} / {h};">
    <img class="ba-img" src="{_to_data_url(after)}" alt="Colorized" draggable="false">
    <img class="ba-img ba-before" src="{_to_data_url(before)}" alt="Original" draggable="false">
    <span class="ba-tag ba-tag-left">Before</span>
    <span class="ba-tag ba-tag-right">After</span>
    <div class="ba-divider"><div class="ba-knob"><span>&#9664;</span><span>&#9654;</span></div></div>
    <input class="ba-range" type="range" min="0" max="100" step="0.1" value="50"
      aria-label="Drag to compare the original and colorized photo"
      oninput="this.parentNode.style.setProperty('--pos', this.value + '%')">
  </div>
  {cap}
</figure>"""


CSS = """
:root, .dark {
  --sv-bg: #f6f0e4; --sv-card: #fffaf0; --sv-ink: #2b2420; --sv-muted: #6f6458;
  --sv-red: #9b2a2a; --sv-gold: #a8823c; --sv-line: #e6dccb;
}
body, gradio-app, .gradio-container, .main, .wrap.app { background: var(--sv-bg) !important; }
.gradio-container { max-width: 1180px !important; margin: 0 auto !important; color: var(--sv-ink); }

/* header */
.sv-header { display:flex; align-items:center; gap:14px; padding: 18px 4px 6px; border-bottom:1px solid var(--sv-line); }
.sv-logo { width:44px; height:44px; border-radius:50%; border:1.5px solid var(--sv-gold); display:grid; place-items:center;
  color: var(--sv-gold); font-size: 22px; }
.sv-brand { font-family: 'Playfair Display', Georgia, serif; font-size: 28px; font-weight: 700; color: var(--sv-ink); }
.sv-brand em { color: var(--sv-red); font-style: italic; }
.sv-hero { padding: 26px 4px 8px; }
.sv-eyebrow { letter-spacing: .18em; text-transform: uppercase; color: var(--sv-gold); font-weight: 700; font-size: 13px; margin:0 0 8px; }
.sv-hero h1 { font-family: 'Playfair Display', Georgia, serif; font-size: clamp(30px, 4.2vw, 46px); line-height: 1.12;
  margin: 0 0 12px; color: var(--sv-ink); font-weight: 700; }
.sv-hero p { color: var(--sv-muted); font-size: 16px; line-height: 1.6; max-width: 760px; margin: 0; }
.sv-note { color: var(--sv-muted); font-size: 13.5px; line-height: 1.55; }

/* panels */
.sv-panel { background: var(--sv-card) !important; border: 1px solid var(--sv-line) !important; border-radius: 18px !important;
  padding: 14px !important; box-shadow: 0 10px 30px -18px rgba(70, 45, 20, .35); }
.sv-section-title { font-family: 'Playfair Display', Georgia, serif; font-size: 20px; font-weight: 700; margin: 2px 0 6px; }
.sv-status { color: var(--sv-muted); font-size: 13.5px; }
.sv-status p { margin: 4px 2px; }

/* before / after slider */
.ba-figure { margin: 0; }
.ba-frame { position: relative; width: 100%; max-height: 78vh; overflow: hidden; border-radius: 18px;
  background: #1d1a17; box-shadow: 0 24px 50px -24px rgba(50, 30, 10, .55); user-select: none; touch-action: pan-y; }
.ba-img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; display:block; pointer-events:none; }
.ba-before { clip-path: inset(0 calc(100% - var(--pos)) 0 0); }
.ba-divider { position: absolute; top: 0; bottom: 0; left: var(--pos); width: 2px; margin-left: -1px;
  background: rgba(255,255,255,.95); box-shadow: 0 0 6px rgba(0,0,0,.35); pointer-events: none; }
.ba-knob { position: absolute; top: 50%; left: 50%; width: 52px; height: 52px; transform: translate(-50%, -50%);
  border-radius: 50%; background: #fff; display: flex; align-items: center; justify-content: center; gap: 4px;
  color: var(--sv-red) !important; font-size: 13px; box-shadow: 0 6px 18px rgba(0,0,0,.35); }
.ba-knob span { color: #9b2a2a !important; }
.ba-tag { position: absolute; top: 16px; padding: 5px 14px; border-radius: 999px; background: rgba(30, 26, 22, .62);
  color: #fff; font-size: 14px; font-weight: 600; letter-spacing: .02em; pointer-events: none; backdrop-filter: blur(4px); }
.ba-tag-left { left: 16px; } .ba-tag-right { right: 16px; }
.ba-range { position: absolute; inset: 0; width: 100%; height: 100%; margin: 0; opacity: 0; cursor: ew-resize;
  -webkit-appearance: none; appearance: none; background: transparent; }
.ba-range::-webkit-slider-thumb { -webkit-appearance: none; width: 2px; height: 100vh; cursor: ew-resize; }
.ba-range::-moz-range-thumb { width: 2px; height: 100vh; border: 0; cursor: ew-resize; }
.ba-range:focus-visible + * , .ba-frame:focus-within .ba-knob { outline: 3px solid rgba(155, 42, 42, .45); }
.ba-caption { text-align: center; color: var(--sv-muted); font-size: 14px; margin: 12px 0 0; }
.ba-empty { min-height: 420px; border: 2px dashed #d9ccb6; border-radius: 18px; display: flex; flex-direction: column;
  align-items: center; justify-content: center; text-align: center; color: var(--sv-muted); padding: 24px; background: #fbf6ec; }
.ba-empty p { margin: 4px 0; line-height: 1.55; } .ba-empty b { color: var(--sv-ink); font-size: 17px; }
.ba-empty-icon { font-size: 40px; color: var(--sv-gold); margin-bottom: 8px; }

/* buttons */
.sv-primary { background: var(--sv-red) !important; color: #fff !important; border: none !important; }
.sv-secondary { background: #fff !important; color: var(--sv-ink) !important; border: 1px solid var(--sv-line) !important; }
footer { display: none !important; }
"""

HEAD = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link href="https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,600;0,700;1,700'
    '&display=swap" rel="stylesheet">'
)

# The palette above is light-only: keep Gradio in light mode even if the OS prefers dark.
FORCE_LIGHT_JS = "() => { document.body.classList.remove('dark'); document.documentElement.classList.remove('dark'); }"


def _theme():
    import gradio as gr

    return gr.themes.Soft(
        primary_hue=gr.themes.colors.red,
        neutral_hue=gr.themes.colors.stone,
        font=[gr.themes.GoogleFont("Be Vietnam Pro"), "system-ui", "sans-serif"],
    ).set(
        body_background_fill="#f6f0e4",
        block_background_fill="#fffaf0",
        block_border_color="#e6dccb",
        input_background_fill="#ffffff",
        button_primary_background_fill="#9b2a2a",
        button_primary_background_fill_hover="#82201f",
        button_primary_text_color="#ffffff",
        slider_color="#9b2a2a",
        checkbox_background_color_selected="#9b2a2a",
        block_label_background_fill="#f3eadb",
        block_label_text_color="#6f6458",
        block_title_text_color="#2b2420",
        block_title_background_fill="transparent",
    )


def _gradio_major() -> int:
    import gradio as gr

    try:
        return int(gr.__version__.split(".")[0])
    except ValueError:
        return 6


def build_demo(pipe: HistoricalPhotoPipeline):
    import gradio as gr

    # The deployed file also stores unused click-hint weights; without hints its output equals plain Stage C v4.
    stem = pipe.colorizer_path.stem
    model_name = "Stage C v4" if stem.startswith("G_v4") else stem

    def _status(res: dict) -> str:
        r_tag = "on (NAFNet)" if res["used_restore"] else "off"
        a_tag = " · film contrast balancing applied" if res.get("used_archival_align") else ""
        return (
            f"Device `{pipe.device}` · Restoration {r_tag} · Colorization automatic{a_tag} · "
            f"`{res['elapsed_ms']:.0f} ms`"
        )

    def _caption(res: dict) -> str:
        parts = ["Drag the handle to compare", f"colorized with {model_name}"]
        if res["used_restore"]:
            parts.append("scratches & dust restored")
        return " · ".join(parts)

    def run_all(orig_img, use_restore, archival_align, use_tta, short):
        if orig_img is None:
            return compare_html(None, None), None, None, "Upload a black-and-white historical photo to begin."
        res = pipe.run(
            orig_img,
            use_restore=use_restore,
            short=int(short),
            archival_align=bool(archival_align),
            use_tta=bool(use_tta),
        )
        slider = compare_html(res["gray_in"], res["colorized"], _caption(res))
        return slider, res["colorized"], res["restored_gray"], _status(res)

    major = _gradio_major()
    # Gradio 6 moved theme/css/head/js from Blocks() to launch(); older versions take them here.
    style_kwargs = dict(theme=_theme(), css=CSS, head=HEAD, js=FORCE_LIGHT_JS)
    blocks_kwargs = {} if major >= 6 else style_kwargs

    with gr.Blocks(title="Vietnamese Historical Photo Colorization", **blocks_kwargs) as demo:
        gr.HTML(
            '<div class="sv-header"><div class="sv-logo">◎</div>'
            '<div class="sv-brand">Viet<em>Color</em></div></div>'
            '<div class="sv-hero"><p class="sv-eyebrow">Deep learning capstone</p>'
            "<h1>Bring old Vietnamese photos back to color</h1>"
            "<p>A two-stage model first restores scratches, dust, grain and fading (Stage R, NAFNet), "
            "then predicts plausible colors (Stage C, adapted cGAN with CLIP context). "
            "Upload a black-and-white photo and drag the slider to compare.</p></div>"
        )

        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=320):
                with gr.Column(elem_classes="sv-panel"):
                    gr.HTML('<div class="sv-section-title">Your photo</div>')
                    inp_upload = gr.Image(label="Black-and-white photo", type="numpy", height=260)
                with gr.Accordion("Settings", open=True, elem_classes="sv-panel"):
                    chk_restore = gr.Checkbox(
                        label="Restore scratches, dust & fading (Stage R)",
                        value=pipe.has_restorer,
                        interactive=pipe.has_restorer,
                    )
                    chk_archival = gr.Checkbox(label="Balance harsh film contrast (prevents neon colors)", value=True)
                    chk_tta = gr.Checkbox(label="Smooth colors (flip test-time augmentation)", value=True)
                    sld_short = gr.Slider(256, 512, value=286, step=32, label="Inference short side (px)")

            with gr.Column(scale=7, min_width=420):
                compare = gr.HTML(compare_html(None, None))
                status_md = gr.Markdown("Ready. Upload a photo to start.", elem_classes="sv-status")
                gr.HTML(
                    '<p class="sv-note">Colors are a plausible prediction by the model, '
                    "not verified historical colors.</p>"
                )
                with gr.Accordion("Download & intermediate results", open=False, elem_classes="sv-panel"):
                    with gr.Row():
                        out_color = gr.Image(label="Colorized result", type="numpy", interactive=False)
                        out_restored = gr.Image(label="Restored luminance (after Stage R)", type="numpy",
                                                interactive=False)

        outs = [compare, out_color, out_restored, status_md]
        inputs = [inp_upload, chk_restore, chk_archival, chk_tta, sld_short]
        for comp in inputs:
            comp.change(run_all, inputs=inputs, outputs=outs)

    demo._vnc_launch_kwargs = style_kwargs if major >= 6 else {}
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--colorizer", type=Path, default=None, help="Stage C checkpoint path (G_ema.pt)")
    ap.add_argument("--restorer", type=Path, default=None, help="Stage R checkpoint path (R_best.pt)")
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
            "No Stage C checkpoint found in checkpoints/.\n"
            "Run `python scripts/fetch_demo_checkpoints.py` or pass `--colorizer <path/to/G_ema.pt>`."
        )

    r_ckpt = a.restorer or (Path(os.environ["VNC_RESTORER"]) if os.environ.get("VNC_RESTORER") else None)
    if r_ckpt is None:
        r_ckpt = find_default_checkpoint(["checkpoints/R_best.pt", "checkpoints/R_ema.pt"])

    pipe = HistoricalPhotoPipeline(c_ckpt, r_ckpt, device=a.device, short=a.short)
    print(f"Loaded colorizer={c_ckpt}, restorer={r_ckpt}, device={pipe.device}")
    demo = build_demo(pipe)
    demo.launch(server_name=a.host, server_port=a.port, share=a.share, **demo._vnc_launch_kwargs)


if __name__ == "__main__":
    main()
