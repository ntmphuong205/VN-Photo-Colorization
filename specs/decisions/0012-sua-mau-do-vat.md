# 0012 – Sửa màu đồ vật (quân phục): pipeline thí nghiệm

Ngày: 2026-11-29 · Trạng thái: Đang chạy

## Bối cảnh
A2-VN v2 (0011) tốt trên ảnh VN nói chung và hết quên COCO, nhưng mũ cối/rằn ri ra đỏ-nâu, áo quân phục ra xanh lam.
Giả thuyết: loss hồi quy (L1 + perceptual) chọn màu "phổ biến" theo ngữ cảnh; đỏ và xanh lá có L gần nhau nên
ảnh xám không phân biệt được, model nghiêng về prior COCO. Cổng tuần 6 của 0001 bị kích hoạt.

## Metric mới (vnc/metrics.py) – LPIPS/CF không bắt được lỗi này
- `hue_acc`: trên pixel GT có màu rõ (chroma > 15), tỉ lệ dự đoán có màu (chroma > 7) và lệch hue < 30°.
- `green_acc`: trên pixel GT xanh lá (hue 105–170°, chroma > 12), tỉ lệ dự đoán ra xanh lá (hue 95–180°, chroma > 7);
  NaN nếu ảnh có < 0,5% pixel xanh lá (trung bình bỏ NaN).
- Kiểm chứng trên ảnh mẫu v2: ảnh mũ cối `green_acc` = 0,00, người lính 0,04, cây/nước 0,6–0,9; GT so với chính nó = 1,0.
  Hạn chế: green_acc trộn cả cây cỏ (dễ) với quân phục (khó) → luôn đọc kèm ảnh mẫu quân phục.

## Pipeline
1. **Vòng 1 (1 fold, video2, so với v2 cùng fold và A2)** – kernel `vnc-colorfix-r1`:
   - C1 `ft_vn_a2_rebal`: L1 có trọng số theo độ hiếm màu GT (w ∝ 1/((1−λ)p̃ + λ/Q), λ = 0,5; prior ước lượng trên train).
   - C2 `ft_vn_a2_cls`: head phân loại ab 529 bin ở 1/4 độ phân giải (từ d2), CE mềm (σ = 5) có cân bằng lại,
     giải mã annealed mean T = 0,38; λ_cls = 2, λ_L1 = 10, perceptual 45, GAN; head lr ×10; 1 epoch đầu không GAN.
   - Cả hai: như v2 (ViCoW fold + vn_train + trộn COCO 50%, 3+3 epoch). Chấm cả G_best và G_final.
2. Đọc kết quả + ảnh mẫu → chọn biến thể / chỉnh tham số (vòng 2 nếu cần: λ, T, oversample quân phục…).
3. Biến thể thắng chạy đủ 4 fold → thay v2 nếu đạt tiêu chí.

## Tiêu chí "đủ tốt" (so với v2 cùng fold)
- `green_acc` trên vn_test_quan_phuc tăng rõ (≥ +0,10) **và** ảnh mẫu mũ cối/quân phục ra xanh lá.
- `hue_acc` trên vn_test không giảm.
- LPIPS vn_test không tệ hơn quá 0,01; LPIPS phim giữ ra không tệ hơn quá 0,015; COCO FID ≤ 12.

## Kết quả vòng 1 (kernel `vnc-colorfix-r1`, fold video2, 2,3 giờ GPU)

Đầu vào sạch. `green_acc`, `hue_acc` ↑; LPIPS ↓. Output tải về `outputs/colorfix_r1/`, ảnh `outputs/compare_colorfix_r1.jpg`.

| Model | LPIPS vn_test | hue_acc vn_test | green_acc quân phục | LPIPS phim video2 | COCO FID |
|---|---|---|---|---|---|
| A2 | 0,196 | 0,429 | 0,209 | 0,237 | 10,1 |
| v2 (mốc) | **0,182** | 0,514 | 0,203 | 0,196 | 10,4 |
| C1 L1 cân bằng lại – final | 0,184 | **0,546** | 0,218 | 0,213 | – |
| C1 – best | 0,186 | 0,536 | 0,239 | 0,215 | 10,6 |
| **C2 phân loại ab – final** | 0,189 | 0,519 | **0,335** | **0,195** | (chưa đo) |
| C2 – best | 0,192 | 0,456 | 0,173 | 0,144 | 24,2 |

**Nhận xét**
- **C1** tăng hue_acc chung (+0,03) nhưng quân phục gần như không đổi. Lý do: xanh lá *không hiếm* (cây cỏ, lúa),
  cái hiếm là liên kết *đồ vật ↔ màu* (mũ/áo → xanh). Cân bằng theo tần suất màu không đánh trúng vấn đề.
- **C2 final** tăng green_acc quân phục +0,13 (đạt tiêu chí số), LPIPS vn_test +0,007 (trong ngưỡng), phim ngang v2.
  Phân loại cho phép model "chọn hẳn" một mode màu thay vì lấy trung vị đỏ/xanh như L1.
- Ảnh mẫu: mũ cối ở chân dung người lính ngả xanh ô liu–vàng (A2 hồng, v2 xanh lam); áo vẫn xám xanh;
  mũ cối bảo tàng vẫn nâu; quân phục kaki CSGT ra hồng ở mọi model → **đúng hướng nhưng chưa đủ**.
- **G_best của head phân loại vô dụng**: chọn theo val L1 thì checkpoint sớm (gần xám, CF 18) thắng → luôn dùng G_final.
  (L1 val thiên vị màu nhạt – cùng bài học "metric ưu tiên an toàn" như LPIPS.)

## Vòng 2 (kernel `vnc-colorfix-r2`, đang chạy)
Tăng tín hiệu liên kết quân phục → màu: C2 + ảnh quân phục train lặp ×3 (C3) / ×6 (C4), COCO giảm 50% → 30%.
So với v2 và C2 final; chấm COCO cho bản final.
