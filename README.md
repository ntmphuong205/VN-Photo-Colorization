# VN Photo Colorization – Phục hồi và tô màu ảnh lịch sử Việt Nam

Đồ án capstone Deep Learning (nhóm 6 người):
*Restoring and Colorizing Vietnamese Historical Photographs with Adapted Conditional GANs*.

README này là **hướng dẫn cho thành viên mới**. Đọc theo thứ tự: mục 1 → 4 để hiểu dự án, mục 5 → 7 khi bắt tay làm.

---

## 1. Đề tài trong 1 phút

- Đầu vào: ảnh lịch sử Việt Nam **đen trắng, thường bị hư hỏng** (nhiễu, mờ, xước).
- Đầu ra: ảnh **đã phục hồi và tô màu**.
- Mô hình chính: **pix2pix** (cGAN, CVPR 2017) được cải tiến dần. **DDColor** (ICCV 2023) là baseline mạnh để so sánh.
- Kiến trúc 2 stage, làm việc trong không gian màu **Lab**:
  - **Stage R** – phục hồi kênh sáng: L hỏng → L sạch.
  - **Stage C** – tô màu: L → ab (2 kênh màu). Ghép ab với L gốc ra ảnh màu.
- Ảnh lịch sử không có "màu thật" để chấm điểm, nên ta đo trên **ảnh màu chuyển sang xám**:
  - **COCO** – ảnh nước ngoài, nhiều, dùng để train chung và đo FID.
  - **ViCoW** – frame 4 phim màu Việt Nam. Chia theo phim (leave-one-film-out: train 3 phim, test phim thứ 4).
  - **Ảnh màu VN nhóm thu thập** – 2.775 ảnh hợp lệ (cập nhật 04/12), 7 nhóm nội dung (950 ảnh quân phục đã gán nhãn đầy đủ 8 loại, áo dài, đồ vật xưa…).
- Cuối dự án có **user study** trên ảnh lịch sử thật.

## 2. Đã làm được gì (cập nhật 08/12)

Nguyên tắc: **mỗi bước chỉ đổi một thứ** và so với ngưỡng nhiễu giữa các seed. Chi tiết số liệu trong `specs/decisions/`.

| Bước | Thay đổi | Kết luận chính | Decision |
|---|---|---|---|
| Baseline DDColor | Không train lại | Mạnh trên COCO (FID 9–10) nhưng **thua cả ảnh xám** trên phim Việt (quân phục ra tím) | 0003 |
| A0 | pix2pix gốc | Tái hiện đúng paper, kể cả lỗi nhạt màu | 0005 |
| A1 | + encoder ResNet34 pretrained | FID −6, hết nhạt màu | 0006 |
| **A2** | + perceptual loss | **FID 10,1 – ngang DDColor-tiny**, nhỏ hơn 2 lần, nhanh hơn ~6 lần → **chọn A2** | 0006, 0007 |
| A3, A4, A2+SN | colorfulness loss, spectral norm, bỏ BN trong D | Không có lợi / chỉ thắng LPIPS vì tô nhạt | 0006, 0007 |
| A2-VN v1 | Fine-tune A2 trên phim ViCoW | Tốt trên phim, nhưng **quên COCO** (FID 10 → 24–29) | 0008 |
| Dữ liệu VN | Xử lý ảnh nhóm thu thập, chia theo group | train 1.830 / val 139 / test 389 | 0010 |
| **A2-VN v2** | + ảnh VN + trộn 50% COCO khi fine-tune | **Hết quên COCO**, tốt nhất trên ảnh VN. Nhưng **quân phục vẫn sai màu** | 0011 |
| Sửa màu đồ vật | Head phân loại màu ab (Zhang 2016), lặp ảnh quân phục, bỏ GAN, quét T | Cải thiện một phần (green_acc quân phục 0,20 → 0,33), chưa đủ; lặp ảnh làm GAN mất ổn định | 0012 |
| Rà soát pipeline | Kiểm tra toàn bộ đường dữ liệu | **Lỗi suy luận ép ảnh về 256×256** (đã sửa, dùng `--resize keep --short 286`); nguyên nhân gốc màu quân phục là **dữ liệu** | 0013 |
| Tô màu có gợi ý | Người dùng chấm 1–2 điểm màu khi model sai (không chấm = tự động) | H2: 3 gợi ý vào quân phục → green_acc 0,25 → 0,39, nhưng chế độ tự động kém v2. | 0014 |
| Làm sạch & gán nhãn quân phục v2 | Cập nhật `vnc-prepare-vn` v2 (04/12), sửa `press` cho `unknown-web`, soi mắt gán nhãn 100% ảnh `quan_phuc` | Xong 533 ảnh cũ (`quan_phuc_labels.csv`) + 950 ảnh v2 (`quan_phuc_labels_v2.csv`); lọc ra **235 `bodoi_oliu`** (187 train / 13 val / 35 test; 226 sạch) và tách sạch 118 ảnh `khong_phai`. | 0015 |
| **A2-VN v3 (`v3oliu2x`)** | Dữ liệu sạch + lặp ×2 `bodoi_oliu` sạch + EMA + aug nhẹ + mặt nạ đo 35 ảnh quân phục | **`mask_green_acc` quân phục 0,115 → 0,419 (EMA) / 0,471 (final)** (~4× v2, CI 95% không chồng lấp), **COCO FID 10,75**, hết sụp GAN. | 0015 |
| **Stage R + Bảng 2×2** | NAFNet 7,75M phục hồi L (không GAN, 10% ảnh sạch) + `C_deg` (`degrade_p=0.5`) | **COCO degraded FID 50,49 → 39,32**, LPIPS `0,468 → 0,367`, ViCoW `0,495 → 0,316`; ảnh sạch hầu như không tụt (`R+C_clean` FID `11,02`, `mask_green` `0,419`). | 0016 |
| **Hint H3 / H3b (`attn_spatial`)** | Zero-interference Cross-Attention + Null token + FiLM + cổng không gian & anchor vùng chưa chấm (1,58M tham số train) | **0 gợi ý giữ 100% (`FID 10,75`)**; **H3b** sửa dứt điểm lỗi nhợt da mặt/nền của H3 (`1g` CF `20,2 → 30,3`, `LPIPS 0,177`), giữ `3g` `mask_green 0,706`, phim `10u` LPIPS `0,077` / `hue 0,790`. | 0017 |
| **DDColor-VN** | Fine-tune `ddcolor_paper_tiny` (55M) trên cùng tập sạch `v3oliu2x` (2 pha, 4 epoch) | Khử ảo giác xanh/hồng (COCO FID `9,87`, ViCoW LPIPS `0,148`), nhưng tụt độ rực (`CF 26–29`, `mask_green 0,074–0,091`) do L1 lấn GAN. `v3oliu2x` (24,5M) nhanh hơn 6× (`23,3 ms`), đúng quân phục gấp 4,6× và có Stage R + Hint H3. | 0018 |
| **A2-VN v4 + H3b (CHỐT)** | + **Frozen VLM CLIP ViT-B/16** (`CLS` + `14×14` zero-init FiLM) + **Self-Attention `/8`** + **Hint H3b** (`27,2M` train, `109 MB`) | **Tự động `k=0`**: `bodoi_oliu mask_green` **`0,602` / `0,618`** (gấp ~7× DDColor-VN, thắng 7/7 nhóm VN, ViCoW `0,162`). **Gợi ý**: **1g `0,681`**, **3g `0,790`** (giữ da mặt/nền ấm), phim `10u` `0,077` → **chốt triển khai**. | 0019 |

**Bài học về metric** (quan trọng khi đọc kết quả):
- LPIPS và L1 **ưu tiên màu nhạt, "an toàn"**: ảnh xám vẫn được điểm khá → không chọn model chỉ bằng LPIPS.
- FID và ΔCF (độ rực) ưu tiên màu đủ rực, nhưng không đo *đúng* màu.
- Vì vậy thêm `hue_acc` (tô đúng tông màu) và `green_acc` (pixel xanh lá có ra xanh lá không) – xem 0012.
- **Luôn xem ảnh mẫu** kèm số liệu.

## 3. Cấu trúc repo

```
src/vnc/            thư viện chính
  color.py            chuyển RGB ↔ Lab, chuẩn hoá L/50−1, ab/110
  degrade.py          giả lập ảnh cũ hư hỏng (cho stage R và tập test xuống cấp)
  datasets.py         Dataset PyTorch + MixSampler (trộn COCO khi fine-tune)
  prep.py             tiền xử lý ảnh, chia tập theo group
  abbins.py           lượng tử hoá màu ab (head phân loại màu)
  metrics.py          PSNR/SSIM, LPIPS, FID/KID, colorfulness, hue_acc, green_acc
  predictors.py       bọc model để chấm điểm: ảnh xám, DDColor, pix2pix, restorer, two_stage
  pipeline.py         pipeline suy luận 2 stage + gợi ý màu + archival tone align + Flip-TTA cho demo
  models/             pix2pix gốc (vendored, giữ LICENSE) + improved.py (v4 CLIP, H3b) + restorer.py (NAFNet)
scripts/            chạy được độc lập (local hoặc trong Kaggle)
  prepare_coco.py / prepare_vicow.py / prepare_vn.py   tiền xử lý từng nguồn dữ liệu
  make_degraded_testset.py                             tạo tập test xuống cấp cố định
  train_pix2pix.py / train_restorer.py / train_ddcolor_vn.py   train các stage
  run_benchmark.py                                     chấm điểm model × tập test → results.json
  fetch_demo_checkpoints.py                            tải 2 checkpoint triển khai (~140 MB) từ GitHub Release
app_slider.py       Demo web Gradio (tiếng Anh, có thanh kéo so sánh trước/sau — khuyến nghị)
app.py              Demo web Gradio (bản tiếng Việt, hiển thị song song)
Dockerfile          đóng gói demo Gradio chạy bằng Docker
configs/            1 file YAML = 1 thí nghiệm (a0…a4, ft_vn_*, stage_r_*)
kaggle/             đóng gói code thành Kaggle notebook
  build_kernel.py     danh sách notebook + cách đóng gói
  kernels/            thân từng notebook
specs/              quyết định thiết kế và kết quả đo (đọc specs/index.md)
data/splits/        danh sách file train/val/test (ảnh thật nằm trên Kaggle)
tests/              pytest
docs/               đề cương gốc, paper tham khảo
```

### 3.1. Hệ chốt vs lịch sử — cần học gì, bỏ qua gì

Repo giữ **toàn bộ** thí nghiệm làm bằng chứng cho báo cáo, nhưng **"code sống" của hệ chốt (0019) chỉ gồm**:

| Việc | File |
|---|---|
| Chạy demo | `app_slider.py` / `app.py` + `src/vnc/pipeline.py` + `scripts/fetch_demo_checkpoints.py` |
| Mô hình | `src/vnc/models/improved.py` (U-Net + CLIP + hint H3b), `models/restorer.py` (NAFNet), `src/vnc/hints.py`, `predictors.py` |
| Train lại bản chốt | `scripts/train_restorer.py` + `configs/stage_r_nafnet.yaml`; `scripts/train_pix2pix.py` + `configs/ft_vn_a2_v4_clip.yaml` → `ft_vn_a2_v4_h3b.yaml` |
| Chấm điểm | `scripts/run_benchmark.py` + `src/vnc/metrics.py` |

**Mọi config/kernel còn lại là lịch sử thí nghiệm** — mỗi file ứng với một dòng trong bảng mục 2 (tra theo `specs/index.md`). Không cần đọc để chạy hệ chốt; chỉ mở khi cần tái lập số liệu của một bước cũ trong báo cáo.

**Không có ảnh trong git.** Toàn bộ dữ liệu và việc train chạy trên Kaggle (GPU T4 miễn phí, ~30 giờ/tuần/tài khoản).

- Tài khoản Kaggle **team**: `nguynthkimchi`. Các notebook (đều private):

  | Notebook | Nội dung |
  |---|---|
  | `vnc-prepare-data` | COCO + ViCoW đã xử lý, tập test xuống cấp |
  | `vnc-prepare-vn` | Ảnh màu VN nhóm thu thập đã xử lý + split |
  | `vnc-a12-pix2pix` | A1, A2 (checkpoint A2 là điểm xuất phát cho mọi fine-tune) |
  | `vnc-ftvn-a2`, `vnc-ftvn-a2-mix` | A2-VN v1, v2 |
  | `vnc-colorfix-r1`, `vnc-colorfix-r2` | Thử nghiệm sửa màu đồ vật |

- Dataset ảnh VN gốc: `hienminhpham/vnc-vn-color-raw` (đã share cho tài khoản team, cập nhật 04/12).
  Ảnh `press-copyright` và `unknown-web` **chỉ dùng nội bộ (train/eval), không đưa vào hình báo cáo/demo**
  (lọc bằng cột `press` trong `splits/vn_meta.csv`).
- Muốn dùng tài khoản team: xin token từ người giữ, lưu ở `~/.kaggle-team/access_token`
  (**không commit, không dán vào chat/log**), rồi luôn chạy kèm biến môi trường:

  ```bash
  export KAGGLE_API_TOKEN="$(cat ~/.kaggle-team/access_token)" KAGGLE_CONFIG_DIR=~/.kaggle-team
  kaggle config view          # phải ra username: nguynthkimchi
  ```

## 5. Cài đặt trên máy

Cần Python 3.11 và [uv](https://github.com/astral-sh/uv).

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch torchvision kornia numpy pillow opencv-python-headless \
    scikit-image lpips torchmetrics torch-fidelity pyyaml tqdm pytest kaggle
.venv/bin/python -m pytest -q          # phải pass hết
```

### Chạy Demo web tương tác (Gradio / Docker)

Demo hỗ trợ đầy đủ **Stage R** (phục hồi xước/bụi/phai) → **Stage C** (`A2-VN v4 CLIP + Hint H3b`), chống nổ màu cho ảnh phim tương phản gắt (`archival_tone_align`), lọc đều màu (`Flip-TTA`), và click trực tiếp lên ảnh để chấm gợi ý màu.

Có 2 giao diện dùng chung backend:
- **`app_slider.py`** *(khuyến nghị)*: giao diện tiếng Anh **VietColor** có **thanh kéo so sánh Trước/Sau** chồng trực tiếp lên nhau (kéo bằng chuột, cảm ứng hoặc phím mũi tên).
- **`app.py`**: giao diện tiếng Việt hiển thị ảnh song song.

**Bước 1 – Cài thêm gói demo** *(chỉ làm 1 lần)*:
```bash
uv pip install --python .venv/bin/python -r requirements-demo.txt
```

**Bước 2 – Tải 2 checkpoint triển khai (~140 MB)** vào thư mục `checkpoints/` (`R_best.pt` và `G_v4_h3b_ema.pt`). Hai file nằm ở GitHub Release [`demo-checkpoints-v1`](https://github.com/ntmphuong205/VN-Photo-Colorization/releases/tag/demo-checkpoints-v1), **không cần token Kaggle**:
```bash
.venv/bin/python scripts/fetch_demo_checkpoints.py
```
- Script dùng `gh release download` nếu máy có [GitHub CLI](https://cli.github.com) đã `gh auth login` (cách này chạy được cả khi repo private), nếu không thì tải thẳng qua HTTPS; tải xong sẽ kiểm tra SHA-256.
- Không muốn chạy script: mở trang Release ở trên (đã đăng nhập GitHub, có quyền xem repo), tải tay 2 file `.pt` rồi đặt vào `checkpoints/`.
- Đường cũ từ Kaggle (cần token team ở `~/.kaggle-team/access_token`): `.venv/bin/python scripts/fetch_demo_checkpoints.py --from-kaggle`.

**Bước 3 – Khởi chạy giao diện web**:
```bash
.venv/bin/python app_slider.py          # mở http://127.0.0.1:7860 (giao diện thanh kéo Trước/Sau)
# hoặc bản tiếng Việt:
.venv/bin/python app.py
```
- Lần chạy đầu tiên với `G_v4_h3b_ema.pt` sẽ tự tải và cache encoder CLIP ViT-B/16 (~343 MB) từ HuggingFace; các lần sau chạy tức thì (~0,3–0,5 giây/ảnh trên Apple MPS / GPU).
- Tuỳ chọn dòng lệnh: `--share` (tạo link công khai tạm cho nhóm xem), `--port 7860`, `--device cpu|mps|cuda`, `--colorizer checkpoints/<file>.pt`, `--restorer checkpoints/R_best.pt`.

**Hoặc chạy bằng Docker** (sau bước 2, khi đã có 2 file `.pt` trong `checkpoints/`):
```bash
docker build -t vnc-demo .
docker run --rm -p 7860:7860 vnc-demo
# Muốn chạy bản tiếng Việt: docker run --rm -p 7860:7860 vnc-demo python app.py --host 0.0.0.0 --port 7860
```

Dữ liệu mẫu nhỏ để viết/debug code (không cần GPU):

```bash
# coco128 (~7 MB) giải nén vào data/raw/coco128; ViCoW mirror tải từ Kaggle rhythmgc/vietnamfilmframe vào data/raw/vicow
.venv/bin/python scripts/prepare_coco.py --coco-root data/raw/coco128/coco128/images --train-dir train2017 \
    --val-dir train2017 --n-train 100 --out data/sample
.venv/bin/python scripts/prepare_vicow.py --vicow-root data/raw/vicow --out data/sample --limit-per-film 40
```

## 6. Quy trình làm một thí nghiệm

1. **Đọc decision liên quan** trong `specs/` để biết đã thử gì, vì sao.
2. **Tạo config mới** trong `configs/` (copy config gần nhất, đổi *một* thứ, ghi chú thích đầu file).
3. **Chạy thử trên máy** vài iteration với dữ liệu mẫu:
   ```bash
   .venv/bin/python scripts/train_pix2pix.py --config configs/<config>.yaml --out runs/smoke \
       --data-root data/sample --max-iters 5 --workers 0
   ```
4. **Thêm notebook** vào `KERNELS` trong `kaggle/build_kernel.py`, build rồi push:
   ```bash
   .venv/bin/python kaggle/build_kernel.py <tên> --user nguynthkimchi
   kaggle kernels push -p kaggle/build/<tên>
   kaggle kernels status nguynthkimchi/<title>
   ```
   Báo nhóm trước khi chạy việc tốn > 3 giờ GPU (quota chung).
5. **Tải kết quả** – chỉ file nhỏ, tránh bị Kaggle chặn (lỗi 429):
   ```bash
   kaggle kernels output nguynthkimchi/<title> -p outputs/<tên> --file-pattern '.*(results\.json|log\.jsonl)$'
   ```
6. **Ghi kết quả** vào `specs/decisions/NNNN-*.md` (bảng số + nhận xét + kết luận) và cập nhật `specs/index.md`.

## 7. Quy ước

- Seed mặc định `2026`. Ảnh lưu JPEG q95 **4:4:4** (không subsampling màu – màu chính là đáp án).
- **Không** dùng split chính thức của ViCoW (trộn các phim → rò rỉ). Ảnh VN chia theo **group**, không theo ảnh.
- Quyết định quan trọng → file decision trong `specs/decisions/`, thêm dòng vào `specs/index.md`.
- Commit nhỏ, message tiếng Anh ngắn gọn. Không commit dữ liệu, checkpoint (`*.pt`), token.
- Notebook Kaggle để **private**.

## 8. Việc đang làm / tiếp theo

0. ~~Gán nhãn ảnh quân phục & lọc dữ liệu sạch + `v3oliu2x`~~ **đã xong (06/12, decision 0015)**: `mask_green_acc` quân phục đạt `0,42–0,47`, COCO FID `10,75`.
1. ~~**Stage R** (phục hồi kênh L) và **bảng 2×2**~~ **đã xong (07/12, decision 0016)**: COCO degraded FID `50,49 → 39,32`, ViCoW LPIPS `0,495 → 0,316`, xóa sạch xước/bụi/nhiễu.
2. ~~**Hint H3** (Zero-interference + Semantic Cross-Attention trên nền `v3oliu2x`)~~ **đã xong (07/12, decision 0017)**: 0 gợi ý giữ 100% (`FID 10,75`), 3 chấm xanh đưa `mask_green_acc` lên `0,740`, phim 10 chấm LPIPS `0,078`.
3. ~~**DDColor-VN**~~ **đã xong (07/12, decision 0018)**: đối chiếu công bằng cùng tập sạch (`vnc-ddcolor-vn`, 2,15 giờ GPU).
4. ~~**Hint H3b (`vnc-hint-r3b`)**~~ **đã xong (07/12, cập nhật 0017)**: sửa dứt điểm lỗi nhợt mặt/vùng chưa chấm của H3.
5. ~~**A2-VN v4 (`vnc-v4-clip`)**~~ **đã xong (08/12, decision 0019)**: `mask_green` tự động đạt `0,602/0,618`, thắng 7/7 nhóm VN, ViCoW LPIPS `0,162`.
6. ~~**Bản chốt `vnc-v4-h3b`**~~ **đã xong (08/12, decision 0019)**: tự động `0,602`, 1 chấm `0,681`, **3 chấm `0,790`**, triển khai hoàn chỉnh trong **Demo Gradio (`app.py`) & `Dockerfile`** (kèm `archival_tone_align` + `Flip-TTA`). Sẵn sàng viết báo cáo & User Study.
