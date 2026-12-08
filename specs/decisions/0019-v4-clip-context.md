# 0019 – A2-VN v4: Tích hợp ngữ cảnh thị giác VLM (`CLIP ViT-B/16`) + Self-Attention + Augmentation tương phản phim cũ (`vnc-v4-clip`)

Ngày: 2026-12-08 · Trạng thái: **Đã chốt** (Kaggle `nguynthkimchi/vnc-v4-clip` v4, **1,52 giờ GPU T4** gồm 0,76 giờ train + full benchmark, 0 lỗi) · Output: `outputs/v4_clip/`.

## 1. Động cơ & thiết kế (`configs/ft_vn_a2_v4_clip.yaml`)

Sau [0015](0015-du-lieu-sach-v3-va-mat-na-quan-phuc.md)–[0018](0018-ddcolor-vn.md) và soi ảnh thực tế (kể cả ảnh phim lịch sử thật thập niên 1940–1950 của Bác Hồ ở Việt Bắc), mô hình tự động `v3oliu2x_ema` còn 3 hạn chế gốc:
1. **Thiếu ngữ cảnh toàn cục (CNN cục bộ)**: hai vai cùng một chiếc áo có thể bị tô lệch màu (nửa xanh dương, nửa tím/đỏ như `tv1_3320`, `tv1_3321`), quân phục tối trong nhà (`tv1_3196`) vẫn bị tô xanh lam, mũ sĩ quan (`tv1_0012`) ngả nâu.
2. **Độ chính xác quân phục tự động (`k = 0`) mới ở mức `0,419`**, chưa đạt ngưỡng `≥ 0,60` khi không có gợi ý.
3. **Lệch phân bố tương phản phim lịch sử thật (*Luminance Distribution Shift*)**: ảnh phim đen trắng thập niên 1940–1950 có `std(L) ≈ 0,31`, tỉ lệ cháy trắng gấp 5× ảnh số chuyển xám (`4,6%` vs `0,9%`), làm `ResNet34-UNet` (chỉ aug `±6%`) dễ nổ màu xanh cyan/vàng neon.

**Giải pháp A2-VN v4** (kích hoạt đúng *cổng tuần 6* ở [0001](0001-kien-truc-va-pham-vi.md) — dùng đặc trưng thị giác VLM thay vì cho LLM sinh chữ bịa màu):
- **Frozen VLM `CLIP ViT-B/16` (`openai`, qua `timm`)**: trích xuất đồng thời vector ngữ cảnh toàn ảnh (`CLS`, 768-d) và bản đồ ngữ nghĩa không gian `14×14` (L2-normalized, chạy `fp16` `no_grad`, **không lưu vào checkpoint** nên `G_ema.pt` giữ nguyên ~**`103 MB`**).
- **`CLIPContextFusion` (Zero-Init FiLM)** ở `/16` (`s4`, 256ch) và `/32` (`b`, 512ch) + **`SelfAttention(128)`** ở `/8` (`d3`): chỉ thêm **`1,10M` tham số train** (tổng G `25,63M`). Khởi tạo 0 tuyệt đối → bước 0 bằng hệt `v3oliu2x_ema`.
- **Warm-start 2 pha an toàn**: nạp `G_ema` + `D` đã ổn định từ `v3oliu2x_f1/ckpt_last.pt`, đóng băng `ResNet34-UNet` ở epoch 0 (`freeze_base_epochs: 1`, `head_lr_mult: 10,0`) để đồng bộ CLIP trước, rồi mở băng tinh chỉnh nhẹ 5 epoch (`lr = 1,5e-5`, EMA `0,995`, loss giữ nguyên y hệt `v3oliu2x`).
- **Mở rộng augmentation tương phản phim cũ**: `l_contrast: [0.82, 1.38]`, `l_shift: 0.07` (kèm `archival_tone_align` + `Flip-TTA` ở lớp suy luận [pipeline.py](../../src/vnc/pipeline.py)).

## 2. Kết quả định lượng (`outputs/v4_clip/bench/results.json`, fold `video2`, `--resize keep --short 286`, `k = 0` tự động)

Quá trình train ổn định mẫu mực: loss D giữ đều `0,467–0,533` suốt 6 epoch, `val_score` (`hue_dcf`) tăng đơn điệu từ `0,332 → 0,392` (đạt đỉnh ở epoch cuối nên `best == ema`).

### 2.1. Tổng quan đa miền (COCO, ViCoW, VN sạch, Quân phục)

| Mô hình (0 gợi ý) | Tham số (train) | Tốc độ T4 (COCO) | COCO LPIPS ↓ / FID ↓ / hue ↑ | ViCoW LPIPS ↓ / ΔCF ↓ / hue ↑ | `vn_test_clean` LPIPS ↓ / hue ↑ / CF *(GT 47,7)* | `bodoi_oliu` **`mask_green_acc`** ↑ *(CI 95%)* | `bodoi_oliu` `mask_hue` ↑ / `mask_de_ab` ↓ |
|---|---:|---:|---|---|---|---|---|
| `ddcolor_tiny_orig` (0018) | 55,0M | 141,7 ms | 0,152 / 10,58 / 0,601 | 0,226 / 15,4 / 0,290 | 0,170 / 0,606 / 42,8 | 0,081 `[0,042–0,130]` | 0,058 / 20,56 |
| `ddcolor_vn_ema_512` (0018) | 55,0M | 139,7 ms | 0,142 / 11,26 / 0,560 | 0,157 / 12,9 / 0,243 | 0,159 / 0,588 / 26,5 | 0,091 `[0,044–0,148]` | 0,062 / 14,37 |
| `v3oliu2x_ema` (0015) | 24,5M | 27,1 ms | 0,169 / **10,75** / 0,515 | 0,176 / 9,0 / 0,276 | 0,182 / 0,527 / 45,2 | 0,419 `[0,338–0,511]` | 0,277 / 17,61 |
| **`v4clip_f1_ema` (= best)** | **25,6M** | **31,0 ms** | **0,163** / 11,14 / **0,536** | **0,163** / 9,0 / 0,281 | **0,179 / 0,573 / 46,1** | **0,602** `[0,527–0,686]` | **0,402 / 13,68** |
| **`v4clip_f1_final`** | **25,6M** | **31,0 ms** | — | **0,162 / 8,9 / 0,291** | **0,179 / 0,581 / 46,8** | **0,618** `[0,543–0,702]` | **0,414 / 13,27** |

### 2.2. Thắng toàn diện trên cả 7 nhóm nội dung Việt Nam (`hue_acc` ↑ / `LPIPS` ↓)

| Tập test VN | `v3oliu2x_ema` | **`v4clip_f1_ema`** | **`v4clip_f1_final`** | Mức tăng `hue_acc` |
|---|---:|---:|---:|---:|
| `vn_test_bodoi_oliu` (`mask_green`) | 0,419 | **0,602** | **0,618** | **+0,183 → +0,199** *(CI 95% tách biệt!)* |
| `vn_test_quan_phuc_clean` (`hue` / `LPIPS`) | 0,448 / 0,190 | 0,470 / **0,185** | **0,475 / 0,185** | +0,027 |
| `vn_test_ranri` (`hue` / `green` / `LPIPS`) | 0,425 / 0,504 / 0,207 | 0,453 / 0,549 / **0,200** | **0,464 / 0,561 / 0,200** | +0,039 (`+0,057 green`) |
| `vn_test_co_bieu_tuong` (`hue`) | 0,643 | 0,704 | **0,715** | **+0,072** |
| `vn_test_do_vat_xua` (`hue` / `LPIPS`) | 0,517 / 0,156 | 0,607 / **0,154** | **0,625** / 0,156 | **+0,108** |
| `vn_test_pho_kien_truc` (`hue` / `LPIPS`) | 0,494 / 0,199 | 0,568 / **0,193** | **0,575** / 0,195 | **+0,081** |
| `vn_test_con_nguoi` (`hue` / `ΔCF`) | 0,438 / 14,7 | 0,481 / 12,9 | **0,488 / 12,7** | **+0,050** |
| `vn_test_nong_thon` (`hue` / `green` / `LPIPS`) | 0,797 / 0,778 / 0,142 | 0,832 / **0,838 / 0,134** | **0,834** / 0,829 / **0,134** | +0,037 (`+0,060 green`) |
| `vn_test_trang_phuc` (`hue` / `ΔCF`) | 0,473 / 17,3 | 0,493 / 15,3 | **0,502 / 15,2** | +0,029 |

## 3. Soi ảnh trực tiếp (`outputs/v4_clip/compare_v4_{bodoi_oliu,vicow,vn_clean}.jpg`)

- **Đột phá thị giác rõ rệt ngay ở chế độ tự động (`k = 0`)**:
  - `tv1_0012` (chân dung tướng): mũ từ màu nâu (`v3`) chuyển sang **xanh ô-liu đậm + vành đỏ + sao vàng sắc nét**!
  - `tv1_3196` (Tướng Ngô Xuân Lịch): toàn bộ quân phục từ xanh lam (`v3`) chuyển sang **xanh rêu K08 chuẩn** + cúc áo vàng + da mặt ấm tự nhiên — không cần 1 chấm gợi ý nào!
  - `tv1_3320`, `tv1_3321` (hội trường sĩ quan): xóa sạch lỗi chia đôi vai xanh dương / tím đỏ của `v3`; **toàn bộ cả hàng chục sĩ quan ngồi phía sau** cũng đồng loạt chuyển đúng xanh ô-liu nhờ tầm nhìn toàn cục của CLIP + Self-Attention!
  - `tv1_3204`: hết lem xanh ở tay áo trái, màu áo đều tăm tắp từ cổ tới hai tay.
  - `vicow_video2` (`frame_0128`, `0125`): hết ám xanh lơ giả tạo trên áo và tóc bé gái, màu lá cây và tông phim tự nhiên hơn hẳn (`LPIPS 0,176 → 0,162`, vượt ảnh xám `0,173` và đạt `hue 0,291` cao hơn cả DDColor gốc lẫn DDColor-VN!).
  - `vn_test_clean` (`tv1_1160`, `1201`, `1224–1227`): khung bằng khen vàng ấm, huân chương đỏ rực (vượt xa DDColor-VN bị xám hóa).
- **Độ trễ rất nhẹ**: chỉ tăng `+3,9 ms/ảnh` trên COCO T4 (`27,1 → 31,0 ms/ảnh`), vẫn **nhanh hơn 4,5×** so với DDColor @ 512 (`139,7 ms/ảnh`).
- **Điểm nhỏ còn lại ở `k = 0`**: `tv1_3203` (hầm địa đạo không quân hiệu) mới chuyển từ xanh jean sang xám-ô-liu trung tính và `tv1_2970` còn chút đốm xanh nhỏ ở đám đông — cả hai sẽ được xử lý triệt để ngay khi gắn **Hint H3b** lên trên `v4_clip`.

## 4. Bản chốt hợp nhất `v4 + Hint H3b` (`nguynthkimchi/vnc-v4-h3b` v1, 1,74 giờ GPU)

Gắn trực tiếp lớp gợi ý cổng không gian **H3b (`attn_spatial` + `anchor_unhinted_w = 120,0`, `1,58M` tham số)** lên trên nền `v4clip_f1_ema` đóng băng 100% (`configs/ft_vn_a2_v4_h3b.yaml`, train 0,66 giờ GPU, checkpoint triển khai `checkpoints/G_v4_h3b_ema.pt` chỉ **109,0 MB**).

### Đối chiếu toàn hệ thống (`v3+H3b` vs **`v4+H3b`**, `outputs/v4_h3b/bench/results.json`)

| Chế độ & tập test | Metric | `v3+H3b` (0017) | `v4_clip` (`k=0`) | **`v4+H3b_ema` (CHỐT)** | Ghi chú |
|---|---|---:|---:|---:|---|
| **`k = 0` (tự động)** COCO `LPIPS` / `FID` | LPIPS / FID | 0,169 / 10,75 | 0,163 / 11,14 | **0,163 / 11,14** | Giữ **100%** `v4_clip` (`0,000` sai lệch) |
| **`k = 0`** `bodoi_oliu` `mask_green` / `m_de` | m_grn / m_de | 0,419 / 17,61 | 0,602 / 13,68 | **0,602 / 13,68** | Vượt `≥ 0,60` hoàn toàn tự động |
| **`1g` `bodoi_oliu`** *(1 chấm xanh)* | `mask_green` *(CI 95%)* | 0,528 `[0,449–0,613]` | 0,602 | **0,681** `[0,610–0,755]` | **+0,153** so với `v3+H3b` nhờ đặc trưng CLIP! |
| **`1g` `bodoi_oliu`** | `LPIPS` ↓ / `CF` / `hue` ↑ | 0,177 / 30,3 / 0,455 | 0,180 / 48,6 / 0,510 | **0,173 / 34,8 / 0,486** | Thắng cả `k=0` lẫn `v3+H3b`, `m_de 10,58` |
| **`3g` `bodoi_oliu`** *(3 chấm xanh)* | `mask_green` *(CI 95%)* | 0,706 `[0,622–0,785]` | 0,602 | **0,790** `[0,730–0,848]` | **Gần 80%!** Vượt cả H3 không anchor (`0,740`) |
| **`3g` `bodoi_oliu`** | `LPIPS` ↓ / `CF` / `m_de` ↓ | 0,191 / 22,6 / 8,92 | 0,180 / 48,6 / 13,68 | **0,183 / 26,3 / 8,74** | `mask_hue 0,570`, da mặt/nền ấm tự nhiên |
| **`1g` `qp_clean`** | `LPIPS` ↓ / `hue` ↑ / `grn` ↑ | 0,178 / 0,457 / 0,542 | 0,185 / 0,470 / 0,433 | **0,175 / 0,472 / 0,590** | Thắng mọi đối thủ ở 1 chấm |
| **`1u` `vn_test_clean`** *(1 chấm bất kỳ)* | `LPIPS` ↓ / `CF` / `m_grn` | 0,167 / 31,7 / 0,460 | 0,179 / 46,1 / 0,602 | **0,163 / 34,6 / 0,607** | Không phá quân phục chưa chấm! |
| **`10u` `vn_test_clean`** | `LPIPS` ↓ / `hue` ↑ | 0,159 / 0,615 | 0,179 / 0,573 | **0,155 / 0,625** | Kỷ lục mới trên tập VN sạch |
| **`10u` `vicow_video2`** | `LPIPS` ↓ / `hue` ↑ / `grn` ↑ | 0,077 / 0,790 / 0,841 | 0,163 / 0,281 / 0,352 | **0,077 / 0,784 / 0,827** | Giữ nguyên đỉnh chất lượng trên phim |

- **Soi ảnh (`outputs/v4_h3b/compare_v4_h3b_bodoi_oliu.jpg`)**: đặc trưng giàu ngữ nghĩa CLIP ở tầng `/16` giúp Cross-Attention của H3b nhận biên vật thể sắc hơn hẳn `v3+H3b` — chỉ **1 chấm xanh** xóa sạch đốm cầu vồng `tv1_2970`, giữ nguyên bục gỗ/cờ đỏ/màn hình xanh ở `tv1_3174`, giữ cúc vàng và da mặt ấm rực ở `tv1_3196`, và 3 chấm đưa `tv1_3203` (địa đạo) lên đúng xanh bộ đội tự nhiên.

## 5. Kết luận chốt cho toàn bộ đồ án

Hệ thống triển khai cuối cùng gồm đúng **2 checkpoint gọn (~140 MB tổng)**:
1. **Stage R**: `checkpoints/R_best.pt` (`NAFNetRestorer`, 7,75M, `31,1 MB` — phục hồi xước/bụi/nhiễu/phai, COCO degraded FID `39,32`, [0016](0016-stage-r-va-bang-2x2-truc-b.md)).
2. **Stage C + Interactive Hint**: `checkpoints/G_v4_h3b_ema.pt` (`A2-VN v4 CLIP + SelfAttn + Hint H3b`, 27,2M tham số train, `109,0 MB` — tự động đạt `mask_green 0,602`, 1 chấm đạt `0,681`, 3 chấm đạt **`0,790`**, kèm `archival_tone_align` + `Flip-TTA` cho ảnh phim lịch sử tương phản gắt trong Demo Gradio `app.py` & `Dockerfile`).
