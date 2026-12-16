# VN Photo Colorization

**Restoring and colorizing Vietnamese historical photographs with a two-stage adapted conditional GAN and vision–language context**

Course project, Introduction to Deep Learning (IT3320E), Hanoi University of Science and Technology.

- Report: [`report/bao-cao-1-cot.pdf`](report/bao-cao-1-cot.pdf) (LaTeX source: [`report/latex/bao-cao-1-cot/`](report/latex/bao-cao-1-cot/))
- Slides: [`report/slides.pdf`](report/slides.pdf) (LaTeX source: [`report/latex/slides/`](report/latex/slides/))
- Design decisions and raw results: [`specs/index.md`](specs/index.md) (in Vietnamese)

---

## 1. Overview

The input is a black-and-white photo, often damaged (scratches, dust, grain, fading). The output is a restored, colorized photo. The system is **fully automatic** and works in CIE **Lab** space:

1. **Stage R (restoration)**: a 7.75M-parameter NAFNet repairs the luminance channel L. It is trained without a GAN loss, so it is not pushed to invent details.
2. **Archival tone alignment**: for high-contrast film (std(L) > 0.25), the tones seen by Stage C are brought closer to its training range to avoid neon colors.
3. **Stage C v4 (colorization)**: a pix2pix-style conditional GAN predicts the ab color channels. It uses a ResNet34 U-Net, scene context from a frozen CLIP ViT-B/16, and self-attention (25.6M trainable parameters). The demo also averages the prediction with that of the mirrored image (flip-TTA).

The predicted colors are combined with the restored L to form the final image.

> Colors are a plausible reconstruction, not a historical record.

## 2. Results

Uniform accuracy (`mask_green_acc`) is measured on 35 hand-verified masks of olive army uniforms. Brackets give the 95% bootstrap confidence interval. All numbers are for automatic colorization of clean inputs.

| Model | Params | T4 ms/image | COCO FID ↓ | Uniform accuracy ↑ |
|---|---:|---:|---:|---:|
| DDColor-tiny (512 px) | 55.0M | 141.7 | 10.58 | 0.081 [0.042, 0.130] |
| DDColor-VN, fine-tuned on our data (512 px) | 55.0M | 139.7 | 11.26 | 0.091 [0.044, 0.148] |
| A2 (pix2pix + ResNet34 + perceptual loss, COCO only) | 24.5M | 21.0 | 10.40 | 0.050 [0.028, 0.078] |
| v3oliu2x (clean Vietnamese data, olive uniforms ×2) | 24.5M | 27.1 | 10.75 | 0.419 [0.338, 0.511] |
| **Stage C v4 (final)** | **25.6M** | **31.0** | 11.14 | **0.602 [0.527, 0.686]** |

On artificially degraded COCO images, adding Stage R lowers FID from **50.49 to 41.92**. This ablation used the v3oliu2x colorizer. With a damage-aware colorizer FID reaches 39.32, but uniform accuracy on clean photos drops, so that variant is not deployed.

**Works well on:** landscapes, clearly lit uniforms, wooden artifacts, flags.
**Still weak on:** plain dark studio backdrops, fire, metal, camouflage, small or distant subjects, and colorful clothing whose true color cannot be inferred from gray levels.

### How we got there

Each step was compared with the previous one, and failed attempts are documented too.

| Step | Change | Outcome | Decision |
|---|---|---|---|
| Baselines | DDColor without retraining | Strong on COCO, but worse than the gray input (LPIPS) on Vietnamese films | 0003 |
| A0 | Original pix2pix | Reproduces the known pale colors | 0005 |
| A1 | + pretrained ResNet34 encoder | Paleness removed | 0006 |
| **A2** | + perceptual loss | COCO FID 10.1–10.3, on par with DDColor-tiny; base of all later models | 0006, 0007 |
| A3, A4 | Colorfulness loss, spectral norm | Rejected (no gain / pale colors) | 0006, 0007 |
| v1 | Fine-tune on Vietnamese films (ViCoW) | Better on films, but forgets COCO (FID 24–29) | 0008 |
| v2 | + Vietnamese photos + 50% COCO | Forgetting solved, uniforms still wrong | 0011 |
| C1–C6 | Loss and sampling changes for uniform color | Did not solve it; led to a full pipeline audit | 0012, 0013 |
| v3 / v3oliu2x | Clean labels, EMA, clean olive-uniform photos ×2 | Uniform accuracy 0.198 → 0.419 | 0015 |
| **Stage R** | NAFNet restorer + 2×2 ablation | Degraded COCO FID 50.49 → 41.92 | 0016 |
| DDColor-VN | DDColor-tiny fine-tuned on the same data | Uniform accuracy only 0.074–0.091 | 0018 |
| **v4 (final)** | + frozen CLIP context + self-attention | Uniform accuracy **0.602** | 0019 |

We also explored user color hints (decisions 0014, 0017 and part of 0019). They are **not part of the final system**; the code and configs remain in the repo only as a record of the experiments.

**Reading the metrics:** LPIPS and L1 reward pale, "safe" colors, so never choose a model on LPIPS alone. Read it together with FID, colorfulness, `hue_acc` and `mask_green_acc`, and always look at sample images.

## 3. Run the demo

Requires Python 3.11 and [uv](https://github.com/astral-sh/uv).

**Step 1: install (once)**

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-demo.txt
```

**Step 2: download the two checkpoints (~140 MB) into `checkpoints/`**

```bash
.venv/bin/python scripts/fetch_demo_checkpoints.py
```

The files come from the GitHub Release [`demo-checkpoints-v1`](https://github.com/ntmphuong205/VN-Photo-Colorization/releases/tag/demo-checkpoints-v1) and are verified with SHA-256. While the repo is private, log in first with the [GitHub CLI](https://cli.github.com) (`gh auth login`), or download both `.pt` files by hand from the release page.

| File | Content |
|---|---|
| `R_best.pt` | Stage R |
| `G_v4_h3b_ema.pt` | Stage C v4. The file also contains weights from the dropped hint experiment; the demo never uses hints, and they do not change the automatic output. |

**Step 3: start the web app**

```bash
.venv/bin/python app_slider.py
```

Then open http://127.0.0.1:7860 and upload a photo. The first run also downloads the CLIP ViT-B/16 encoder (~343 MB) from Hugging Face and caches it. After that, an image takes about 0.3 s on an Apple-silicon laptop; larger photos take longer.

Two interfaces share the same backend:

- `app_slider.py` (recommended): English, with a draggable before/after slider.
- `app.py`: Vietnamese, with side-by-side images.

| Setting in `app_slider.py` | Default | When it matters |
|---|---|---|
| Restore scratches, dust & fading (Stage R) | on | Damaged photos |
| Balance harsh film contrast | on | Old high-contrast prints; has no effect on normal photos |
| Smooth colors (flip test-time augmentation) | on | Reduces color blotches |
| Inference short side (px) | 286 | Keep the default, which is the size used in our evaluation |

Command-line options: `--port 7860`, `--host`, `--device cpu|mps|cuda`, `--share` (temporary public link), `--colorizer <file.pt>`, `--restorer <file.pt>`.

**Docker** (after step 2):

```bash
docker build -t vnc-demo .
docker run --rm -p 7860:7860 vnc-demo
```

## 4. Repository structure

```
app_slider.py, app.py   Gradio demos
Dockerfile              container for the demo
src/vnc/                main library
  pipeline.py             two-stage inference, tone alignment, flip-TTA
  predictors.py           model wrappers for inference and benchmarking
  models/                 pix2pix (vendored, with its license), improved.py (Stage C), restorer.py (Stage R)
  color.py                RGB <-> Lab conversion and normalization
  datasets.py, prep.py    datasets, COCO mixing, preprocessing, group-based splits
  labels.py               uniform labels and clean splits
  degrade.py              simulated photo damage
  metrics.py              PSNR/SSIM, LPIPS, FID/KID, colorfulness, hue and uniform accuracy
  hints.py, abbins.py     from earlier experiments (hints.py is still needed to load the checkpoint)
scripts/                data preparation, training, benchmark, checkpoint download
configs/                one YAML file per experiment
kaggle/                 packages the code as Kaggle notebooks
data/                   labels and split lists (no images)
specs/                  decision records 0001-0019 (in Vietnamese)
report/                 report and slides (PDF and LaTeX)
docs/                   proposal, data guides, reference paper
tests/                  pytest suite
```

Files needed to reproduce the final system:

| Task | Files |
|---|---|
| Train Stage R | `scripts/train_restorer.py` + `configs/stage_r_nafnet.yaml` |
| Train Stage C | `scripts/train_pix2pix.py` + `configs/a2_perceptual.yaml` → `ft_vn_a2_v3_oliu2x.yaml` → `ft_vn_a2_v4_clip.yaml` (pass the previous checkpoint with `--init`) |
| Evaluate | `scripts/run_benchmark.py` + `src/vnc/metrics.py` |

## 5. Data

Historical photos have no true colors to compare against, so models are trained and scored on color photos converted to gray.

- **COCO**: general photos, used for pretraining and FID.
- **ViCoW**: frames from four Vietnamese color films, split by film (train on three, test on the fourth). Do not use the official split, because it mixes frames of the same film.
- **Vietnamese color photos collected by the team**: 2,775 photos in seven categories, split by event group into 2,165 train / 156 validation / 454 test. A perceptual-hash check found no test photo with a near-duplicate in the training set. The 950 uniform photos were labelled by hand.

**Images and checkpoints are not stored in git.** Data and training runs live in private notebooks on the team's Kaggle account. Photos marked `press-copyright` or `unknown-web` are for internal training and evaluation only.

To use the team account, ask its owner for the token, save it to `~/.kaggle-team/access_token`, never commit or share it, then run:

```bash
export KAGGLE_API_TOKEN="$(cat ~/.kaggle-team/access_token)" KAGGLE_CONFIG_DIR=~/.kaggle-team
kaggle config view
```

## 6. Development

Install the full environment and run the tests:

```bash
uv pip install --python .venv/bin/python torch torchvision timm kornia numpy pillow opencv-python-headless \
    scikit-image lpips torchmetrics torch-fidelity pyyaml tqdm pytest kaggle
.venv/bin/python -m pytest -q
```

Create a small local sample (no GPU needed). First place coco128 in `data/raw/coco128` and the ViCoW mirror (Kaggle dataset `rhythmgc/vietnamfilmframe`) in `data/raw/vicow`:

```bash
.venv/bin/python scripts/prepare_coco.py --coco-root data/raw/coco128/coco128/images --train-dir train2017 \
    --val-dir train2017 --n-train 100 --out data/sample
.venv/bin/python scripts/prepare_vicow.py --vicow-root data/raw/vicow --out data/sample --limit-per-film 40
```

To run an experiment:

1. Read the related decision record in `specs/decisions/`.
2. Copy the closest config in `configs/` and change one thing.
3. Smoke-test it locally:
   ```bash
   .venv/bin/python scripts/train_pix2pix.py --config configs/<config>.yaml --out runs/smoke \
       --data-root data/sample --max-iters 5 --workers 0
   ```
4. Add the notebook to `KERNELS` in `kaggle/build_kernel.py`, then build and push it:
   ```bash
   .venv/bin/python kaggle/build_kernel.py <name> --user <kaggle-user>
   kaggle kernels push -p kaggle/build/<name>
   ```
5. Record the results in a new file in `specs/decisions/` and add it to `specs/index.md`.

Conventions: evaluate with `--resize keep --short 286`; save images as JPEG quality 95 with 4:4:4 chroma; keep Kaggle notebooks private; never commit data, checkpoints (`*.pt`) or tokens.
