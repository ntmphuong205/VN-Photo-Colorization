# 0016 – Stage R (NAFNet phục hồi kênh L) & Bảng 2×2 (Trục B)

Ngày: 2026-12-07 · Trạng thái: **Kết quả đo** (Kaggle `nguynthkimchi/vnc-stage-r-2x2` v6, ~6,5 giờ GPU, fold `video2`)

## Bối cảnh
- Tên đề tài là *Restoring and Colorizing Vietnamese Historical Photographs with Adapted Conditional GANs* và Decision 0001
  chốt kiến trúc 2 stage **R + C** cùng bảng ablation **2×2 (Trục B)**.
- Decision 0003 chứng minh đầu vào xuống cấp phá hỏng mọi model tô màu (COCO LPIPS `0,14 → 0,47`, FID `9 → 49`, PSNR-L ~20 dB)
  do kênh sáng `L` bị xước/bụi/phai/mờ được ghép thẳng vào ảnh đầu ra.

## Thiết kế thí nghiệm
1. **Stage R (`src/vnc/models/restorer.py`, `scripts/train_restorer.py`, `configs/stage_r_nafnet.yaml`)**:
   - **Kiến trúc**: `NAFNetRestorer` nhẹ (7,75M tham số, `width=32`, `enc=[1,1,1,4]`, `mid=2`, `dec=[1,1,1,1]`), học phần dư
     `L_hat = clamp(L_deg + delta, -1, 1)`, dùng `LayerNorm2d` (không BatchNorm), tự đệm phản chiếu bội số 16.
   - **Không GAN** (theo 0001 để tránh bịa chi tiết lịch sử); loss = `Charbonnier L1` (float32) + `0,15·MultiScaleSobel`
     + `0,05·VGG16-BN Perceptual` (trên `L` lặp 3 kênh).
   - **Dữ liệu**: COCO 20k + ViCoW fold 1 + `vn_train_clean` (23.270 ảnh), `degrade_p = 0,9` (chỉ dùng `TRAIN_KINDS`:
     `blur, fade, grain, scratch, dust, jpeg`; **giữ `stain` và `vignette` làm holdout**; **10% giữ nguyên ảnh sạch**
     để R không làm hỏng ảnh sạch). Train 3,0 giờ (8,6 epoch, 12.523 iter, AMP + EMA `0,995`).
2. **Stage C degradation-aware (`configs/ft_vn_a2_v3_oliu2x_deg.yaml`)**:
   - Giống hệt `v3oliu2x` (0015), khởi tạo từ A2, cùng ngân sách 3+3 epoch (0,78 giờ), **chỉ bật `degrade_p = 0,5`**
     → so 2×2 hoàn toàn công bằng với `C_clean` (`v3oliu2x_f1_ema`).
3. **Chấm đủ 6 cấu hình** (`gray`, `R_only`, `C_clean`, `C_deg`, `R+C_clean`, `R+C_deg`) ở chuẩn `--resize keep --short 286`,
   trên cả đầu vào **xuống cấp (`degraded`)** lẫn **sạch (`clean`)**, gồm COCO test (4.794 ảnh, có FID), ViCoW `video2` (535 frame),
   `vn_test_clean` (434 ảnh), và `vn_test_bodoi_oliu` (35 ảnh có mặt nạ quân phục). Tự tách `seen_only` vs `with_holdout` (`stain`/`vignette`).

## Kết quả Bảng 2×2 (fold `video2`)

### A. Đầu vào XUỐNG CẤP (`degraded`, gồm cả holdout `stain`/`vignette`)

| Cấu hình | COCO `PSNR-L` ↑ | COCO `SSIM-L` ↑ | COCO `LPIPS` ↓ | **COCO `FID`** ↓ | ViCoW `PSNR-L` ↑ / `LPIPS` ↓ | `vn_test_clean` `PSNR-L` ↑ / `LPIPS` ↓ / `hue` ↑ | `bodoi_oliu` `mask_green` ↑ / `mask_de_ab` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gray` (đầu vào hỏng) | – | – | – | – | 19,64 / 0,504 | 19,70 / 0,526 / 0,000 | 0,000 / 13,28 |
| `R_only` (chỉ phục hồi L) | **22,26** | **0,788** | 0,416 | 84,24 | **23,60** / 0,337 | **22,15** / 0,426 / 0,000 | 0,000 / 13,28 |
| `C_clean` (không R, C sạch) | 19,65 | 0,678 | 0,468 | 50,49 | 19,63 / 0,495 | 19,68 / 0,471 / 0,424 | 0,187 / 18,77 |
| `C_deg` (không R, C deg-aware) | 19,65 | 0,678 | 0,456 | 48,05 | 19,63 / 0,497 | 19,68 / 0,455 / **0,484** | 0,262 / 17,81 |
| **`R + C_clean`** | 22,24 | **0,788** | 0,368 | 41,92 | 23,58 / **0,316** | 22,11 / 0,369 / 0,431 | 0,283 / **16,45** |
| **`R + C_deg` (đầy đủ 2 stage)** | 22,25 | **0,788** | **0,367** | **39,32** | 23,59 / 0,327 | 22,13 / **0,365** / 0,461 | **0,321** / 17,28 |

*(So với DDColor-large trên COCO degraded ở 0003: LPIPS 0,469 / FID 49,2 → `R + C_deg` vượt xa: **LPIPS 0,367 / FID 39,32**!)*

### B. Đầu vào SẠCH (`clean` — kiểm tra ảnh hưởng phụ khi bật R và C_deg)

| Cấu hình | COCO `PSNR-L` | COCO `SSIM-L` | COCO `LPIPS` ↓ | **COCO `FID`** ↓ | ViCoW `LPIPS` ↓ | `vn_test_clean` `LPIPS` ↓ / `hue` ↑ | `bodoi_oliu` `mask_green` ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `R_only` | 42,57 | 0,992 | 0,235 | 33,43 | 0,194 | 0,261 / 0,000 | 0,000 |
| `C_clean` (mốc sạch) | 57,78 | 0,999 | **0,169** | **10,75** | **0,176** | **0,182** / 0,527 | **0,419** |
| `C_deg` | 57,26 | 0,999 | 0,177 | 12,19 | 0,194 | 0,190 / **0,545** | 0,320 |
| **`R + C_clean`** | 42,09 | 0,992 | 0,174 | **11,02** | **0,178** | 0,185 / 0,524 | **0,419** |
| `R + C_deg` | 42,10 | 0,991 | 0,183 | 12,28 | 0,195 | 0,193 / 0,542 | 0,324 |

### C. Khả năng tổng quát sang kiểu hỏng chưa thấy khi train (`seen_only` vs `with_holdout: stain/vignette`)

| Tập (`degraded`) | Nhánh `seen_only` (`C_clean` → `R+C_deg`) | Nhánh `with_holdout` (`C_clean` → `R+C_deg`) |
|---|---|---|
| COCO test (`n=1189` / `3605`) | `PSNR-L` 21,49 → **26,04 dB** (+4,55) · `SSIM-L` 0,703 → **0,822** · `LPIPS` 0,447 → **0,344** | `PSNR-L` 19,04 → **21,00 dB** (+1,96) · `SSIM-L` 0,670 → **0,777** · `LPIPS` 0,475 → **0,375** |
| ViCoW `video2` (`n=121` / `414`) | `PSNR-L` 20,73 → **27,99 dB** (+7,26) · `SSIM-L` 0,665 → **0,857** · `LPIPS` 0,526 → **0,303** *(R+C_clean)* | `PSNR-L` 19,31 → **22,31 dB** (+3,00) · `SSIM-L` 0,685 → **0,811** · `LPIPS` 0,486 → **0,319** *(R+C_clean)* |
| `vn_test_clean` (`n=118` / `316`) | `PSNR-L` 21,82 → **26,13 dB** (+4,31) · `SSIM-L` 0,721 → **0,837** · `LPIPS` 0,439 → **0,339** | `PSNR-L` 18,88 → **20,63 dB** (+1,75) · `SSIM-L` 0,692 → **0,795** · `LPIPS` 0,482 → **0,375** |

## Nhận xét & Soi ảnh (`outputs/stage_r_2x2/compare_2x2_bodoi_oliu_deg.jpg`, `runs/stage_r_nafnet/samples/ep08.jpg`)
1. **Stage R là đóng góp định lượng lớn nhất trên ảnh cũ xuống cấp**:
   - Chỉ thêm `C_deg` mà không có `R` chỉ giảm COCO FID `50,49 → 48,05` (−2,4) và LPIPS `−0,012` vì kênh `L` bị xước/bụi/phai vẫn dán thẳng ra ảnh cuối.
   - Thêm **Stage R** kéo COCO LPIPS giảm mạnh `−0,101` (`0,468 → 0,367`), **FID giảm `−11,17`** (`50,49 → 39,32`), ViCoW LPIPS giảm `−0,179` (`0,495 → 0,316`), `bodoi_oliu` `mask_green_acc` tăng `0,187 → 0,283` (`R+C_clean`) / **`0,321`** (`R+C_deg`).
   - Soi ảnh trực tiếp (`tv1_0012`, `tv1_3174`, `tv1_3204`, `tv1_3320`, và 8 frame phim lịch sử `ep08.jpg`): **vết xước dọc dài, đốm bụi trắng/đen, nhiễu hạt phim và lớp mờ phai biến mất gần như hoàn toàn**, nét mặt và chi tiết quân phục được giữ trung thực (không bịa chi tiết giả).
2. **Nhờ 10% ảnh sạch khi train, Stage R gần như KHÔNG làm giảm chất lượng trên ảnh sạch**:
   - `R_only` trên ảnh sạch đạt **42,6–49,5 dB PSNR-L (`SSIM-L = 0,992`)**.
   - `R + C_clean` trên ảnh sạch giữ gần nguyên mốc `C_clean`: COCO FID `10,75 → 11,02` (+0,27), ViCoW LPIPS `0,176 → 0,178`, và `bodoi_oliu` `mask_green_acc` **giữ nguyên `0,419`**!
3. **Đánh đổi rõ ràng giữa `R + C_clean` và `R + C_deg`**:
   - **`R + C_deg`** mạnh nhất trên ảnh hỏng nặng (`COCO FID 39,32`, `vn_test hue 0,461`, `bodoi_oliu mask_green 0,321`), nhưng trả giá nhỏ trên ảnh sạch (`COCO FID 12,28`, `bodoi_oliu clean 0,324`).
   - **`R + C_clean`** đạt cân bằng xuất sắc trên cả ảnh sạch lẫn ảnh hỏng (`COCO clean FID 11,02`, `bodoi_oliu clean 0,419`, `ViCoW degraded LPIPS 0,316`).
   - Trong demo thực tế: mặc định dùng `R + C_clean` (hoặc cho phép bật/tắt Stage R), còn `R + C_deg` cho ảnh bị ố/hỏng nặng.
4. **Tổng quát holdout (`stain`/`vignette`)**: Stage R vẫn cải thiện rõ rệt (+1,75 đến +3,0 dB PSNR-L, +0,10 đến +0,125 SSIM-L, −0,10 đến −0,17 LPIPS) trên ảnh có vết ố/tối góc chưa từng thấy khi train, dù còn khoảng cách ~3–5 dB so với các kiểu hỏng đã thấy (`+4,3` đến `+7,3` dB) — điểm phân tích trung thực rất tốt cho phần *Limitations* của báo cáo.

## Kết luận
- **Hoàn thành Trục B (Bảng 2×2) của Decision 0001** với kết quả thuyết phục cả về định lượng lẫn trực quan.
- Tiếp tục đẩy **Bước 3 (`vnc-hint-r3`)** và **Bước 4 (`vnc-ddcolor-vn`)** tuần tự từng kernel một.
