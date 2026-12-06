# 0015 – Dữ liệu quân phục sạch (v2), EMA, `G_best` hue_dcf và mặt nạ đo màu quân phục (`v3_clean`)

Ngày: 2026-12-06 · Trạng thái: **Kết quả đo** (Kaggle `nguynthkimchi/vnc-v3-clean` v2, 3,19 giờ GPU, fold `video2`)

## Bối cảnh
- 0012–0014: sau 3 vòng sửa loss/oversample và 2 vòng gợi ý (H1/H2), nút thắt chính vẫn là **nhiễu dữ liệu quân phục**
  (tập test cũ 73 ảnh có 22 `khong_phai` và chỉ 10 `bodoi_oliu`), **oversample bẩn gây sụp GAN** (0012 vòng 2),
  **chọn `G_best` theo `val_l1_ab` thiên vị ảnh nhạt** (0013 A2), và **`green_acc` trộn cây cỏ nền với quân phục** (0013 D).
- Ngày 04/12, dataset `hienminhpham/vnc-vn-color-raw` được bổ sung 469 ảnh `quan_phuc` (`tv1_5*`). Ngày 05/12,
  chạy lại `nguynthkimchi/vnc-prepare-vn` v2 (CPU, 2.775 ảnh hợp lệ, sửa `unknown-web` → `press = 1`) và soi mắt
  gán nhãn 100% 8 lớp cho cả `data/labels/quan_phuc_labels.csv` (533 ảnh cũ) và `data/labels/quan_phuc_labels_v2.csv`
  (950 ảnh bản 04/12).

## Thiết kế cải thiện (Bước 1)
1. **Lọc split sạch (`src/vnc/labels.py`, `scripts/build_clean_splits.py`)**:
   - Loại **120 ảnh nhiễu** khỏi `vn_train` (96 `khong_phai`, 13 `nuoc_ngoai`, 11 tag xấu `watermark`/`xoay_90_do`/`trung`)
     → `vn_train_clean` (2.045 ảnh), `vn_val_clean` (147 ảnh).
   - Tách tập sạch chuyên biệt: `vn_train_bodoi_oliu` (**178 ảnh sạch**), `vn_test_bodoi_oliu` (**35 ảnh sạch**),
     `vn_test_quan_phuc_clean` (121 ảnh), `vn_test_clean` (434 ảnh).
2. **Mặt nạ quân phục tách cây cỏ nền (`scripts/make_uniform_masks.py`, `data/labels/masks_bodoi_oliu.npz`)**:
   - DeepLabV3-ResNet101 (lớp `person`, nở biên nhẹ ôm mũ cối) giao với dải màu Lab quân phục thực tế
     (`a < -2,5`, `chroma > 4`, `hue 88°–225°`, `L 8–85`) — bắt được cả ô-liu nắng ấm lẫn K08 sĩ quan xanh rêu đậm
     trong nhà (mà ngưỡng cũ `chroma > 12, hue 105–170°` bỏ sót). Đã soi mắt kiểm duyệt toàn bộ 35/35 mặt nạ
     (độ phủ 1,56%–42,80%, trung vị 13,42%).
   - Metric mới trong `src/vnc/metrics.py` + `scripts/run_benchmark.py --masks`: `mask_green_acc`, `mask_hue_acc`,
     `mask_de_ab` (kèm khoảng tin cậy bootstrap 95%).
3. **Nâng cấp train (`src/vnc/datasets.py`, `scripts/train_pix2pix.py`)**:
   - Augmentation nhẹ chống D học thuộc: `scale [0.9, 1.2]`, `rotate ±6°` (reflect border), `l_contrast [0.94, 1.06]`, `l_shift ±0.05`.
   - EMA cho Generator (`ema_decay: 0.995`, lưu `G_ema.pt`).
   - Validation giữ tỉ lệ (`short=286`), log `val_hue_acc`/`val_green_acc`/`val_dcf`, chọn `G_best` theo `hue_dcf`.
4. **2 biến thể đối chiếu trên fold `video2`** (khởi tạo từ A2, 3+3 epoch, trộn COCO 50%):
   - `v3clean` (`configs/ft_vn_a2_v3_clean.yaml`): `vn_train_clean` + EMA + aug nhẹ + `hue_dcf`.
   - `v3oliu2x` (`configs/ft_vn_a2_v3_oliu2x.yaml`): giống hệt `v3clean`, chỉ lặp nhẹ **×2** tập 178 ảnh `vn_train_bodoi_oliu`.
   - Chấm cùng điều kiện (`--resize keep --short 286`) với 3 mốc cũ: `a2`, `v2_f1_best`, `h1_f1_final`.

## Kết quả (`outputs/v3_clean/bench/results.json`, fold `video2`, đầu vào sạch)

| Model | `mask_green_acc` ↑ *(35 ảnh `bodoi_oliu`, CI 95%)* | `mask_hue_acc` ↑ | `mask_de_ab` ↓ | `vn_test_clean` `hue_acc` / `LPIPS` | `vicow_video2` `LPIPS` | **COCO `FID`** ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `a2` (chỉ COCO) | 0,050 `[0,028–0,078]` | 0,033 | 38,15 | 0,463 / 0,203 | 0,262 | 10,40 |
| `v2_f1_best` (A2-VN v2 cũ) | 0,115 `[0,076–0,163]` | 0,073 | 18,25 | 0,517 / **0,177** | **0,157** | 11,62 |
| `h1_f1_final` (tốt nhất trước đây) | 0,218 `[0,165–0,276]` | 0,128 | 19,37 | **0,549** / 0,182 | 0,161 | 11,65 |
| `v3clean_f1_best` (ep 3) | 0,131 | 0,081 | 21,56 | **0,558** / 0,182 | 0,183 | – |
| `v3clean_f1_ema` | 0,198 `[0,142–0,261]` | 0,114 | 21,12 | 0,520 / 0,180 | 0,173 | **10,58** |
| `v3clean_f1_final` | 0,218 `[0,162–0,280]` | 0,122 | 20,97 | 0,520 / 0,183 | 0,175 | – |
| `v3oliu2x_f1_best` (ep 2) | 0,216 | 0,122 | 20,69 | 0,534 / 0,182 | 0,181 | – |
| **`v3oliu2x_f1_ema`** | **0,419** `[0,338–0,511]` | **0,277** | **17,61** | 0,527 / 0,182 | 0,176 | **10,75** |
| **`v3oliu2x_f1_final`** | **0,471** `[0,389–0,563]` | **0,324** | **16,54** | 0,522 / 0,182 | 0,174 | – |

## Phân tích & Soi ảnh (`outputs/v3_clean/compare_bodoi_oliu_final.jpg`)
1. **Đúng màu trên đúng vùng quân phục tăng ~4×, có ý nghĩa thống kê**: `mask_green_acc` tăng từ `0,115` (`v2`) và
   `0,218` (`h1`) lên **`0,419` (`v3oliu2x_ema`)** và **`0,471` (`v3oliu2x_final`)** — CI 95% bootstrap tách hẳn không
   chồng lấp; `mask_de_ab` giảm xuống `16,54` (thấp nhất).
2. **Giải quyết triệt để lỗi sụp GAN khi oversample (0012 vòng 2)**: loss `D` giữ cực ổn định `0,48–0,52` suốt 6 epoch
   (so với `0,13` ở C4), và **COCO FID cải thiện còn `10,58–10,75`** (tốt hơn cả `v2` 11,62 và `h1` 11,65, sát `a2` 10,40).
3. **Tách rõ đóng góp giữa lọc sạch và lặp ×2 sạch**: `v3clean` một mình chỉ đạt `0,198–0,218` (ngang `h1`); chính việc
   **lặp nhẹ ×2 đúng 178 ảnh `bodoi_oliu` sạch kèm aug nhẹ** đã đẩy `mask_green_acc` tăng gấp đôi (`0,218 → 0,471`) mà
   không phá hỏng COCO FID hay các nhóm VN khác.
4. **Hạn chế còn lại khi soi ảnh mẫu**:
   - Một vài ảnh sĩ quan trong nhà (`tv1_3320`, `tv1_3321`) ngực áo ra xanh rêu nhưng vai/tay áo vẫn hơi lem đỏ-tím
     (thiếu lan màu toàn cục; bản `ema` dịu hơn `final`).
   - Ca dã chiến thiếu quân hàm rõ (`tv1_3203` — hầm địa đạo) mọi model tự động vẫn tô xanh xám → xác nhận cần kết hợp
     với **tô màu có gợi ý H3** cho ảnh lịch sử mơ hồ.
   - `G_best` chọn trên toàn bộ `vn_val_clean` (chỉ có 12/283 ảnh `bodoi_oliu`) dừng ở epoch 2–3, sớm hơn pha hội tụ màu
     quân phục (epoch 4–5: `G_ema` / `G_final`).

## Kết luận
- **`v3oliu2x` (`G_ema` / `G_final`) là mốc tự động tốt nhất hiện tại cho ảnh lịch sử / quân phục VN**, cân bằng cả
  màu quân phục (`mask_green_acc` 0,42–0,47), ảnh VN tổng thể (`vn_test_clean` `hue_acc` 0,527) và không quên COCO (`FID` 10,75).
- Sẵn sàng dùng bộ dữ liệu sạch + quy trình này làm nền cho:
  1. **Bước 2**: Stage R (phục hồi kênh L) + Stage C degradation-aware + **Bảng 2×2 (Trục B)**;
  2. **Bước 3**: **Hint H3** (Zero-interference + Semantic Cross-Attention) xây trên nền `v3oliu2x`;
  3. **Bước 4**: **DDColor-VN** trên cùng tập sạch để so sánh công bằng.
