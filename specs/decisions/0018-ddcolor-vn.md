# 0018 – Đối chiếu công bằng DDColor-VN vs Adapted cGAN (`v3oliu2x` + Hint H3)

Ngày: 2026-12-07 · Kernel: `nguynthkimchi/vnc-ddcolor-vn` (v2, 2,15 giờ GPU T4; 0 lỗi) · Output cục bộ: `outputs/ddcolor_vn/`.

## 1. Mục tiêu và thiết lập công bằng

Để trả lời câu hỏi phản biện cốt lõi của đồ án — *"nếu fine-tune baseline mạnh DDColor (ICCV 2023) trên chính bộ dữ liệu lịch sử Việt Nam sạch thì nó so với cGAN cải tiến của nhóm ra sao?"* — ta thực hiện fine-tune `ddcolor_paper_tiny` (ConvNeXt-T + Multi-scale Color Decoder, **55,0M** tham số) theo chiến lược 2 pha đã chốt ở [0003](0003-baseline-ddcolor-va-vram.md):

- **Dữ liệu y hệt `v3oliu2x` ([0015](0015-du-lieu-sach-v3-va-mat-na-quan-phuc.md))**: ViCoW fold 1 (giữ ra `video2`) + `vn_train_clean` (2.045 ảnh) + lặp ×2 `vn_train_bodoi_oliu` sạch (178 ảnh) + trộn 50% COCO train mỗi epoch (6.896 ảnh/epoch), augmentation nhẹ y hệt (`scale 0.9–1.2`, `rotate ±6°`, `l_contrast`, `l_shift`).
- **Huấn luyện (`configs/ft_vn_ddcolor_tiny.yaml`, `scripts/train_ddcolor_vn.py`)**:
  - Kích thước 256×256, batch 8 × grad_accum 2 (= 16), AMP fp16, EMA (`0.995`).
  - Pha 1: đóng băng G, warm-up PatchGAN D (`2,77M`) 800 iter (`lr_D = 1e-4`).
  - Pha 2: train chung G+D trong 4 epoch (3.448 bước, ~33,5 phút trên T4) với differential LR (`lr_encoder = 2e-6`, `lr_decoder = 2e-5`, cosine decay), loss `lambda_l1 = 100.0`, `lambda_perc = 45.0`, `lambda_gan = 0.1` (không dùng `ColorfulnessLoss`).
- **Chấm đối chiếu cùng một lần chạy (`scripts/run_benchmark.py`, đầu vào sạch)**:
  - `ddcolor_tiny_orig` (512×512 gốc), `ddcolor_vn_ema_256` (256×256), `ddcolor_vn_ema_512` (512×512), `ddcolor_vn_best_512` (chọn theo `hue_dcf`), và **`v3oliu2x_ema`** (Adapted cGAN 24,5M, `--resize keep --short 286`, 0 gợi ý).

## 2. Kết quả định lượng

### 2.1. Tổng quan COCO (4.794 ảnh), ViCoW (`video2`, 267 ảnh), và ảnh VN sạch (`vn_test_clean`, 418 ảnh)

| Mô hình | Tham số | Tốc độ T4 (ms/ảnh) | COCO LPIPS ↓ | COCO FID ↓ | COCO CF *(GT 43,6)* | ViCoW LPIPS ↓ | ViCoW CF / ΔCF *(GT 29,5)* | `vn_test_clean` LPIPS ↓ | `vn_test_clean` hue ↑ | `vn_test_clean` CF *(GT 47,7)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ddcolor_tiny_orig` (512) | 55,0M | 141,7 | 0,152 | 10,58 | 42,6 | 0,226 | 41,8 / 15,4 | 0,170 | **0,606** | 42,8 |
| `ddcolor_vn_ema_256` | 55,0M | 43,9 | **0,131** | **9,87** | 28,7 | **0,148** | 18,8 / 11,6 | **0,151** | 0,565 | 29,4 |
| `ddcolor_vn_ema_512` | 55,0M | 139,7 | 0,142 | 11,26 | 26,3 | 0,157 | 17,1 / 12,9 | 0,159 | 0,588 | 26,5 |
| `ddcolor_vn_best_512` *(epoch 0)* | 55,0M | 139,7 | — | — | — | 0,226 | 41,8 / 15,4 | 0,170 | 0,606 | 42,8 |
| **`v3oliu2x_ema` (cGAN, 0 gợi ý)** | **24,5M** | **23,3** | 0,169 | 10,75 | **41,6** | 0,176 | **26,9 / 9,0** | 0,182 | 0,527 | **45,2** |
| *Tham chiếu `h3attn_ema` (10 chấm, 0017)* | *26,1M* | *~27* | *—* | *—* | *—* | ***0,078*** | *—* | *0,111* | ***0,762*** | *—* |

### 2.2. Trọng tâm miền Việt Nam — Quân phục (`vn_test_bodoi_oliu`, 35 mặt nạ chuẩn; `quan_phuc_clean`, `ranri`, `haiquan_trang`)

| Mô hình | `bodoi_oliu` **`mask_green_acc`** ↑ (CI 95%) | `bodoi_oliu` `mask_hue_acc` ↑ | `bodoi_oliu` `mask_de_ab` ↓ | `bodoi_oliu` CF / ΔCF *(GT 51,1)* | `qp_clean` LPIPS ↓ | `ranri` green ↑ | `haiquan_trang` LPIPS ↓ |
|---|---|---|---|---|---|---|---|
| `ddcolor_tiny_orig` | 0,081 `[0,042–0,130]` | 0,058 | 20,56 | 49,9 / 13,1 | 0,171 | 0,621 | 0,180 |
| `ddcolor_vn_ema_256` | 0,074 `[0,028–0,131]` | 0,056 | 14,60 | 29,3 / 22,4 | **0,167** | 0,577 | **0,152** |
| `ddcolor_vn_ema_512` | 0,091 `[0,044–0,148]` | 0,062 | 14,37 | 29,6 / 21,9 | 0,171 | **0,634** | 0,167 |
| **`v3oliu2x_ema` (cGAN, 0 gợi ý)** | **0,419** `[0,338–0,511]` | **0,277** | 17,61 | **48,1 / 14,8** | 0,190 | 0,504 | 0,202 |
| *Tham chiếu `h3attn_ema` (3 chấm xanh, 0017)* | ***0,740*** `[0,659–0,814]` | ***0,618*** | ***8,55*** | *—* | *0,180* | *—* | *—* |

## 3. Phân tích định tính (soi ảnh) & chẩn đoán cơ chế

Soi trực tiếp 3 lưới đối chiếu `outputs/ddcolor_vn/compare_ddcolor_{bodoi_oliu,vicow,vn_clean}.jpg` và `runs/ddcolor_vn_f1/samples/ep03.jpg`:

1. **Điểm DDColor-VN làm tốt hơn DDColor gốc rõ rệt**:
   - **Khử sạch các ảo giác màu xanh dương / hồng tím chói** của `ddcolor_tiny_orig`: `tv1_0012` (hết biến quân phục tướng thành áo cảnh sát xanh dương), `tv1_3203` & `tv1_3204` (hết biến áo bộ đội thành xanh jean), `frame_0128` (hết loang đỏ-xanh lên áo bé gái), `frame_0153` (hết tô mũ bộ đội thành màu hồng).
   - Nhờ backbone ConvNeXt-T (55M) học ngữ nghĩa tổng quát tốt hơn, ảnh ít bị đốm lem cầu vồng/tím ở đám đông (`tv1_2970`, vai áo `tv1_3320`/`tv1_3321`) hơn cGAN 0 gợi ý.
   - Kéo LPIPS phim `vicow_video2` giảm mạnh từ `0,226 → 0,148` (256) / `0,157` (512) và đạt COCO FID **`9,87`** (256).

2. **Chẩn đoán trung thực vì sao DDColor-VN bị nhạt màu & không tăng `mask_green_acc`**:
   - Trên ảnh mẫu, toàn bộ đầu ra của `ddcolor_vn_ema` bị **giảm mạnh độ bão hoà về tông xám-nâu-ô-liu nhạt**: `CF` tụt từ `42,6 → 28,7` (COCO), `41,8 → 18,8` (ViCoW, GT 29,5), `49,9 → 29,3` (`bodoi_oliu`, GT 51,1); ảnh lá cờ/huân chương `tv1_1201` gần như biến thành ảnh xám trắng!
   - **Nguyên nhân gốc trong hàm loss (`log.jsonl`)**: ở epoch 0–3, tổng `G_L1 (6,8–7,2) + G_perc (6,4–6,5) ≈ 13,5` áp đảo `G_GAN (0,135–0,338)` khoảng **50–100 lần**, đồng thời cấu hình fine-tune không bật `ColorfulnessLoss` (khác paper DDColor gốc vốn dùng `lambda_gan = 1.0`, `lambda_cf = 0.5` so với `lambda_l1 = 0.1`). Vì vậy mô hình rơi vào **bẫy hồi quy trung bình L1** (tô nhạt về xám để giảm `L1`/`mask_de_ab` `20,56 → 14,37` và thắng LPIPS/PSNR — lặp lại đúng bài học về metric ở A4 [0007](0007-chon-pix2pix-tot-nhat.md)).
   - Cũng vì nhạt màu ngay từ epoch 0 (`val_cf_pred: 38,54 → 23,30`), bộ chọn checkpoint `G_best` theo `hue_dcf` (từ [0015](0015-du-lieu-sach-v3-va-mat-na-quan-phuc.md)) đã giữ lại epoch 0 (`ddcolor_vn_best_512 == ddcolor_tiny_orig`) — xác nhận `hue_dcf` phát hiện hiệu quả hiện tượng tụt độ rực màu.
   - **Lưu ý khoa học cho báo cáo**: ta không kết luận *"DDColor không thể học màu xanh bộ đội"*, mà kết luận chính xác rằng **fine-tune DDColor-tiny (55M) rất nhạy với tỉ lệ loss L1/GAN/Colorfulness**, dễ tụt độ bão hoà nếu dùng công thức L1+Perceptual chuẩn của pix2pix; trong khi cGAN cải tiến ổn định hơn ở độ rực tự nhiên.

3. **Lợi thế tổng thể của hệ thống Adapted cGAN (`Stage R + v3oliu2x + Hint H3`) cho đồ án**:
   - **Nhẹ và nhanh vượt trội**: `24,5M` tham số (**nhỏ hơn 2,2×**), suy luận **`23,3 ms/ảnh`** (**nhanh hơn 6,0×** so với DDColor-tiny @ 512 `139,7 ms/ảnh`, nhanh hơn 1,9× so với DDColor-tiny @ 256 `43,9 ms/ảnh`) — chạy mượt thời gian thực trong Demo Gradio trên CPU/MPS.
   - **Màu sắc lịch sử sống động & đúng miền**: `v3oliu2x_ema` giữ đúng độ rực ảnh thật (`CF 48,1` vs GT `51,1`; ViCoW `ΔCF = 9,0` tốt nhất mọi mô hình), tô đúng màu cờ đỏ (`tv1_1160`) và đạt **`mask_green_acc = 0,419`** (gấp **4,6×–5,7×** DDColor-VN, CI 95% tách biệt hoàn toàn).
   - **Hệ thống hoàn chỉnh 2-Stage + Tương tác mà DDColor không có**:
     - Khi ảnh đầu vào xuống cấp (xước, bụi, phai), **Stage R + Stage C** đạt COCO degraded FID **`39,32`** (hơn DDColor-large `49,2` ~10 điểm, [0016](0016-stage-r-va-bang-2x2-truc-b.md)).
     - Khi gặp vùng mơ hồ gây lem màu nhẹ ở chế độ tự động (`tv1_2970`, `tv1_3196`, `tv1_3320`), **Hint H3** (+1,58M tham số, giữ nguyên 100% chế độ tự động tại `k = 0`) cho phép người dùng chấm 1–3 điểm để đẩy `mask_green_acc` lên **`0,740`** (`mask_de_ab 8,55`) và xóa sạch mọi vết lem ([0017](0017-hint-h3-cross-attention.md)).

## 4. Kết luận & việc tiếp theo

- **Hoàn tất đủ 4 trụ cột thực nghiệm chính** của đồ án (0015: dữ liệu sạch + mặt nạ; 0016: Stage R + bảng 2×2 Trục B; 0017: Hint H3 Cross-Attention; 0018: đối chiếu DDColor-VN công bằng).
- Tổng quota GPU đã dùng tuần này: ~**13,6 / 30 giờ** (còn ~16,4 giờ).
- **Bước kế tiếp**: đẩy kernel đơn lẻ `nguynthkimchi/vnc-hint-r3b` (~1,5 giờ GPU) đã chuẩn bị sẵn (`hints: "attn_spatial"` + `anchor_unhinted_w: 120.0`) để kiểm chứng cải tiến giữ rực vùng chưa chấm (mặt / cờ đỏ) khi chấm 1–3 điểm xanh, sau đó cập nhật checkpoint Demo Gradio và làm đánh giá người dùng (user study) trên tập ảnh lịch sử không thuộc `press`.
