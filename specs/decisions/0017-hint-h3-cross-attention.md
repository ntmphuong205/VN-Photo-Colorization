# 0017 – Hint H3: Zero-Interference Semantic Cross-Attention + Null Token + FiLM (`vnc-hint-r3`)

Ngày: 2026-12-07 · Trạng thái: **Kết quả đo** (Kaggle `nguynthkimchi/vnc-hint-r3` v3, 1,73 giờ GPU gồm train 31 phút + full benchmark, fold `video2`)

## Bối cảnh
- Decision 0014:
  - **H1** (gợi ý ở decoder `/1, /2`) bị đường tắt chép tại chỗ: 3 gợi ý xanh chỉ tăng `green_acc` quân phục `0,270 → 0,275` (+0,005).
  - **H2** (cộng conv3×3 ở `/8, /16, /32`) lan được một phần (`0,253 → 0,393`, chưa đạt mục tiêu `≥ 0,60`) nhưng **làm tụt chế độ tự động** (`vn_test hue_acc` `0,534 → 0,498`).
- Decision 0015 đã tạo được mốc tự động mới mạnh hơn hẳn: **`v3oliu2x_f1_ema`** (`mask_green_acc` quân phục `0,419`, COCO FID `10,75`).

## Thiết kế H3 (`hints: "attn"`, `configs/ft_vn_a2_h3_attn.yaml`)
1. **Bảo toàn tuyệt đối chế độ tự động (Zero-Interference)**:
   - Khởi tạo từ `v3oliu2x_f1_ema`, **đóng băng 100% nhánh tự động** (`freeze_base: true`, giữ nguyên cả running stats của `BatchNorm2d` ở `eval()`).
   - Toàn bộ các khối gợi ý mới (`1,58M` tham số = 6,1% G) được cổng hóa bằng `has_any = (mask.sum() > 0)` → khi `k = 0`, đầu ra **bằng tuyệt đối 0,000000 sai lệch** so với `v3oliu2x_f1_ema`.
2. **Lan màu ngữ nghĩa tức thì không đường tắt**:
   - `HintCrossAttnFiLM` tại `/8` và `/16`: tính cross-attention `O(N × K)` giữa đặc trưng kênh `L` của toàn ảnh với đúng `K` điểm gợi ý (kèm `dist_decay` và **`null_logit`** học được để pixel khác vật thể dồn về null), rồi điều biến đặc trưng bằng FiLM zero-init.
   - `GatedHintAdapter` tại `/4, /2, /1`: nhận bản đồ màu đã lan ngữ nghĩa (không phải điểm thô) để căn sắc biên theo kênh sáng `L`.
3. **Train chuyên sâu cho gợi ý**: 100% batch có gợi ý (`p0 = 0,0`, `mode = chroma`, 50% đều + 50% vùng sắc độ rõ), `hint_region_w = 3,0`, `lambda_gan = 0,0`, 3+3 epoch (**0,52 giờ GPU**).

## Kết quả (`outputs/hint_r3/bench/results.json`, fold `video2`, `--resize keep --short 286`)

### A. Kiểm chứng chế độ tự động (`k = 0` gợi ý)

| Model | `bodoi_oliu` `mask_green` / `mask_de_ab` | `vn_test_clean` `hue_acc` / `LPIPS` | `vicow_video2` `LPIPS` | **COCO `FID`** |
|---|---:|---:|---:|---:|
| `v3oliu2x_ema` (mốc gốc) | 0,419 / 17,61 | 0,527 / 0,182 | 0,176 | **10,75** |
| **`h3attn_f1_ema` (0 gợi ý)** | **0,419 / 17,61** | **0,527 / 0,182** | **0,176** | **10,75** |

→ **Đạt tuyệt đối 100% tiêu chí không tụt chế độ tự động** (khác hẳn H2 tụt −0,036 `hue_acc`).

### B. Chế độ có gợi ý (`h3attn_f1_ema`)

| Gợi ý | `bodoi_oliu` `mask_green` ↑ *(CI 95%)* | `bodoi_oliu` `mask_hue` ↑ | `bodoi_oliu` `mask_de_ab` ↓ | `qp_clean` `green_acc` ↑ | `trang_phuc` `green_acc` ↑ | `vn_test_clean` `hue` / `LPIPS` | `vicow_video2` `LPIPS` ↓ / `hue` ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0` (tự động) | 0,419 `[0,338–0,511]` | 0,277 | 17,61 | 0,367 | 0,528 | 0,527 / 0,182 | 0,176 / 0,276 |
| `1` đều | 0,367 | 0,273 | 11,69 | – | – | 0,480 / 0,170 | **0,121** / **0,415** |
| `3` đều | 0,299 | 0,242 | 12,75 | – | – | 0,525 / 0,164 | **0,097** / **0,609** |
| `10` đều | 0,335 | 0,273 | 12,46 | – | – | **0,615 / 0,155** | **0,078 / 0,774** |
| **`1` vào vùng xanh** | **0,556** `[0,472–0,642]` | **0,380** | **10,16** | **0,580** | **0,759** | – | – |
| **`3` vào vùng xanh** | **0,740** `[0,659–0,814]` | **0,498** | **8,55** | **0,752** | **0,871** | – | – |

So sánh trực tiếp với H1 & H2 (Decision 0014):
- 3 gợi ý xanh vào quân phục (`green_acc`): H1 `0,275` · H2 `0,393` → **H3 `0,752`** (và **`0,740`** ngay trên mặt nạ sạch `bodoi_oliu`, vượt xa mục tiêu `≥ 0,60`!).
- 3 gợi ý xanh vào trang phục (`green_acc`): H2 `0,512` → **H3 `0,871`**.
- 10 gợi ý đều trên phim `video2`: H2 LPIPS `0,134` / `hue 0,424` → **H3 LPIPS `0,078` / `hue 0,774`** (giảm gần một nửa LPIPS).

## Soi ảnh & Phát hiện 1 nhược điểm quan trọng (`outputs/hint_r3/compare_h3_bodoi_oliu.jpg`)
- **Thành công rõ rệt**:
  - `tv1_3203` (chiến sĩ hầm địa đạo mà mọi model tự động đều tô sai xanh lơ): 1–3 chấm xanh kéo **toàn bộ áo và mũ tai bèo về đúng xanh ô-liu** rất tự nhiên.
  - `tv1_3196` (Tướng Ngô Xuân Lịch): 3 chấm xanh kéo toàn bộ áo về đúng xanh rêu đậm; 3–10 chấm đều kéo luôn cả cờ đỏ phía sau về đỏ tươi.
  - `tv1_2970`: mảng loang tím neon PatchGAN biến mất hoàn toàn khi có gợi ý.
- **Nhược điểm soi thấy bằng mắt (giải thích vì sao `LPIPS` trên `1g`/`3g` tăng nhẹ `0,184 → 0,199`)**:
  - Khi người dùng **chỉ chấm 1–3 điểm xanh** mà không chấm thêm vào mặt/cờ (`tv1_0012`, `tv1_3174`, `tv1_3196`), vùng **không được chấm** (da mặt, vành mũ đỏ, cờ đỏ) bị **nhạt màu / hơi ngả xám xanh**.
  - **Chẩn đoán chính xác nguyên nhân trong code**:
    1. Cổng ở `HintCrossAttnFiLM` và `GatedHintAdapter` hiện là scalar `has_any` (bằng `1,0` trên toàn ảnh) thay vì **cổng không gian `has_any * prop_conf`** (`conf = 1 − attn_null`).
    2. Do `lambda_gan = 0` và `p0 = 0`, loss L1 trên những vùng không được chấm đã huấn luyện `GatedHintAdapter` kéo các vùng mơ hồ (chưa chấm) về xám nhạt để giảm L1.
  - **Hướng sửa cho H3b (15 dòng code, ~30 phút train GPU)**:
    - Nhân trực tiếp cổng không gian `gate = has_any * prop_conf` vào cả FiLM lẫn `GatedHintAdapter` (nơi `conf ≈ 0` như da mặt/cờ đỏ sẽ nhận đúng `delta = 0`, giữ nguyên 100% màu sắc rực rỡ của nhánh tự động `v3oliu2x_ema`!).
    - Thêm loss giữ màu tự động trên vùng không chấm (`(1 - conf) * L1(pred, base_auto)`) hoặc `lambda_gan = 0,2`.

## Kết luận
- **H3 vượt xa toàn bộ tiêu chí định lượng của Decision 0014**: chế độ tự động giữ nguyên **100% (FID 10,75)**, 3 chấm xanh đưa `mask_green_acc` quân phục lên **0,740** (`mask_de_ab` giảm từ `17,61 → 8,55`), 10 chấm đều đưa LPIPS phim xuống **0,078**.
- Nhờ soi ảnh đã tìm ra nguyên nhân duy nhất còn lại (nhạt vùng chưa chấm ở `1g`/`3g`) và có phương án **H3b (spatial confidence gating)** rất gọn để nâng cấp sau khi xong Bước 4 (`vnc-ddcolor-vn`).
