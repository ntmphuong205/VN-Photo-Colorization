# 0020 – Degradation v2 (vân giấy/halftone/watermark) + Stage R v2 → chốt hệ HYBRID

Ngày: 2026-12-08 · Trạng thái: **Đã chốt** (Kaggle `hienminhpham/vnc-stage-r-v2` v3, 6,27 giờ GPU T4, 0 lỗi) · Output: `Data/so_sanh_v4/`, checkpoints xem mục 5.

## 1. Động cơ

Ảnh tư liệu VN thật nhiều khi là **ảnh chụp lại từ bản in** (sách/báo cũ): vân giấy, lưới halftone, watermark — các kiểu hỏng mà degradation v1 (xước/bụi/nhiễu/phai) chưa mô phỏng. Model vì vậy "sụp" trên đúng loại ảnh mà đề tài nhắm tới.

## 2. Thiết kế

- `src/vnc/degrade.py`: thêm `TRAIN_KINDS_V2` = v1 + `paper` (vân giấy), `halftone` (lưới chấm in), `watermark`; holdout test riêng `print_v2` = "photographed print" (tổ hợp cả ba + chụp lệch sáng) — **không trùng** phân bố train để đo khái quát hóa.
- Train lại trên Kaggle (tài khoản phụ hienminhpham vì team hết quota): `stage_r_nafnet_v2.yaml` (R_v2, 3,0h) và `ft_vn_a2_v3_oliu2x_deg_v2.yaml` (C_deg_v2, init A2, 1,5h).
- Tập test `print_v2` sinh TRƯỚC khi train trong kernel (fail-fast — run 1 chết sau 3h50' vì symlink read-only, xem lịch sử commit).

## 3. Kết quả (benchmark trong kernel, coco_test 4794 + vn_test_clean 434)

**Tập print_v2 (ảnh in chụp lại — câu hỏi chính):**

| spec | psnr_L coco/vn | dcf coco/vn | hue coco/vn | lpips coco/vn |
|---|---|---|---|---|
| gray | 20,17/20,52 | — | — | 0,555/0,577 |
| R_v1 | 24,32/24,80 | — | — | 0,443/0,451 |
| **R_v2** | **25,61/26,13** | — | — | **0,370/0,382** |
| R1+C_deg1 | 24,31/24,78 | 17,40/19,55 | 0,410/0,408 | 0,401/0,401 |
| **R2+C_deg2** | 25,59/26,12 | **16,68/16,35** | **0,478/0,504** | **0,324/0,321** |
| R2+C_clean (đối chứng) | 25,54/26,04 | 19,03/20,35 | 0,413/0,435 | 0,323/0,327 |

- R_v2 hơn R_v1 **+1,3 dB** PSNR-L; đối chứng R2+C_clean cho thấy phần cải thiện màu chủ yếu do **C được train với degradation v2**, không chỉ do R.
- **Hồi quy trên tập v1 + ảnh sạch: không tụt, còn nhỉnh hơn** (clean vn psnr_L R_v2 44,26 vs R_v1 43,52; hue clean 0,556 vs 0,542).

## 4. Đối đầu trực tiếp với v4 ([0019](0019-v4-clip-context.md)) → quyết định HYBRID

Chạy CÙNG `run_benchmark.py` (keep/286, k=0, 434 ảnh vn_test_clean, CI 95%) cho 3 cấu hình:

| Cấu hình | Ảnh sạch: hue / dcf / lpips | Print_v2: hue (CI) / dcf / lpips |
|---|---|---|
| R_v2 + C_deg_v2 | 0,556 / 14,6 / 0,195 | **0,506 [0,483–0,529] / 16,5 / 0,321** |
| R_v1 + v4+H3b (0019) | **0,571 / 13,3 / 0,182** | 0,433 [0,407–0,460] / 19,2 / 0,399 |
| **HYBRID: R_v2 + v4+H3b** | **0,570 / 13,4 / 0,183** | 0,497 / 18,4 / **0,322** |

- Ảnh sạch: v4 thắng (CI hue chồng nhưng lpips/dcf rõ). Print: C_deg_v2 thắng, **CI hue tách hẳn** so với hệ 0019 nguyên bản.
- **HYBRID ăn cả hai miền**: bằng v4 trên ảnh sạch, cứu v4 trên ảnh in (lpips 0,399 → 0,322 chỉ nhờ thay R_v1 → R_v2).
- Soi mắt 7 ảnh thật ngoài tập (Hội An, chân dung, ảnh in cổ): HYBRID thắng/đồng hạng 5/7; DDColor gần như không tô được ảnh in cổ.

**Quyết định: hệ triển khai = `stage_r_nafnet_v2.pt` + `G_v4_h3b_ema.pt` (HYBRID).** `app.py`/`app_slider.py` đã ưu tiên R_v2 tự động khi có file. Hậu xử lý chống lem theo vùng (`src/vnc/antibleed.py`, có test) là tùy chọn trong demo.

## 5. Lấy checkpoint

```bash
# 2 checkpoint 0019 như cũ:
python scripts/fetch_demo_checkpoints.py
# Stage R v2 + C_deg_v2 (dataset riêng tư của team):
KAGGLE_CONFIG_DIR=~/.kaggle-team kaggle datasets download nguynthkimchi/vnc-ckpt-deg-v2 -p checkpoints --unzip
```

## 6. Cập nhật 09/12/2026 — quyết định triển khai cuối của nhóm

Nhóm thống nhất **triển khai bản 0019 nguyên bản (`R_best.pt` + `G_v4_h3b_ema.pt`)**: trên ảnh demo thực tế khác biệt thị giác giữa R_v1 và R_v2 không đủ lớn để giữ thêm một checkpoint trong hệ chốt. `app.py`/`app_slider.py` quay lại mặc định `R_best.pt`.

Kết quả degradation v2 (mục 3–4) **giữ nguyên giá trị** làm chương robustness của báo cáo: chứng minh bằng số rằng pipeline chịu được ảnh in chụp lại và chỉ ra cách cải thiện tiếp (fine-tune v4 với degradation v2). Checkpoint R_v2/C_deg_v2 vẫn tải được từ dataset `nguynthkimchi/vnc-ckpt-deg-v2` khi cần tái lập.

## 7. Việc tiếp theo (chưa làm)

- **Hợp nhất thật sự**: fine-tune v4 với degradation v2 (~1,5h GPU) — kỳ vọng thắng cả hai miền bằng MỘT checkpoint C, khi đó bỏ được C_deg_v2.
- Màu HYBRID trên ảnh in còn nhạt (CF 35 vs GT 47,7) — chính là lý do cần thí nghiệm trên.
- Kiểm tra cảnh báo rò rỉ split ViCoW theo frame (dự án Sắc Việt phát hiện): cân nhắc chia theo phim.
