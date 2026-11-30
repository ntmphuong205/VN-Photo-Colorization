# 0014 – Tô màu có gợi ý (user hints) + làm sạch dữ liệu quân phục

Ngày: 2026-11-30 · Trạng thái: Đã chạy H1, H2 (1 fold); tạm dừng chờ dữ liệu mới

## Bối cảnh
- 0012/0013: sau 3 vòng thử, màu quân phục chỉ cải thiện một phần. Nguyên nhân gốc là dữ liệu (pixel quân phục xanh
  ~0,1% dữ liệu train, nhiễu nhãn trong nhóm quân phục). Màu "đúng lịch sử" của ảnh 1945–1975 vốn cần người hiểu biết
  quyết định – model không tự biết được.
- Đã phân tích hướng chỉ làm sạch dữ liệu: rẻ (lọc tay 30–45 phút) nhưng một mình nó gần như chắc chắn chưa đủ
  (sau lọc còn ~150–250 ảnh bộ đội ô liu; lặp ảnh làm GAN mất ổn định – 0012 vòng 2).

## Quyết định (user duyệt 30/11)
Làm song song, tách vai:
1. **Nhóm**: gán nhãn 533 ảnh quân phục (`data/labels/quan_phuc_labels.csv`) và thu thêm ~500 ảnh bộ đội ô liu
   (hướng dẫn: `docs/huong-dan-gan-nhan-quan-phuc.md`). Có ích cho mọi hướng: tập train sạch hơn, tập test quân phục
   đo chính xác hơn.
2. **Model**: tô màu có gợi ý kiểu Zhang et al. 2017 ("Real-Time User-Guided Image Colorization").
   - **Không gợi ý** → tô tự động như v2 (50% mẫu train có 0 gợi ý). Người dùng chỉ chấm 1–2 điểm khi thấy sai.
   - Về sau có thể tự đặt gợi ý: phân đoạn theo văn bản (CLIPSeg / Grounding DINO + SAM) tìm "quân phục", "cờ"
     + bảng quy tắc màu do nhóm/chuyên gia soạn (vd quân phục bộ đội → ô liu).

## Thiết kế (H1)
- Gợi ý = ô vuông 3–9 px mang màu ab trung bình của ảnh thật; G nhận thêm 3 kênh [a, b, mask] (`vnc/hints.py`).
- Train: 50% mẫu 0 gợi ý; còn lại k ~ Geometric(1/8), tối đa 32; vị trí đều trên ảnh.
- G (`ResNet34UNet(hints=True)`): gợi ý được chiếu bằng conv 3×3 **khởi tạo 0** rồi cộng vào đặc trưng ở 4 tầng
  (encoder /2, /4; decoder /2, /1) → lúc khởi tạo G y hệt A2, nạp toàn bộ checkpoint cũ (test kiểm chứng).
  Lớp gợi ý lr ×10.
- Công thức còn lại như v2: khởi tạo A2, ViCoW fold + vn_train + trộn 50% COCO, L1 + perceptual + GAN, 4+4 epoch.
- Kernel `vnc-hint-r1` (fold video2), chấm **giữ tỉ lệ** (0013):
  - 0 gợi ý: so với v2 và C2 (chế độ tự động không được kém v2 quá ngưỡng nhiễu);
  - 1/3/10 gợi ý đặt đều (giao thức Zhang 2017) trên vn_test, quân phục, phim;
  - 1/3 gợi ý đặt trong vùng GT xanh lá (mô phỏng người dùng chấm vào quân phục) trên quân phục, trang phục.

## Tiêu chí
- 0 gợi ý: LPIPS/hue_acc vn_test không kém v2 quá 0,01 / 0,02.
- 1–3 gợi ý vào vùng xanh: green_acc quân phục tăng rõ (mục tiêu ≥ 0,6) và ảnh mẫu mũ cối/áo ra ô liu.

## Kết quả H1 – `vnc-hint-r1` (fold video2, train 0,85 giờ, giữ tỉ lệ cạnh ngắn 286)

Chế độ tự động (0 gợi ý):

| Model | vn_test LPIPS | vn_test hue_acc | QP hue_acc | QP green_acc | phim LPIPS / hue | COCO FID |
|---|---|---|---|---|---|---|
| v2 (G_best) | **0,175** | 0,534 | 0,482 | 0,237 | 0,157 / 0,297 | 11,62 |
| C2 (cls, final) | 0,178 | 0,534 | 0,467 | **0,315** | 0,161 / 0,323 | 13,69 |
| H1 (G_final) | 0,180 | **0,570** | **0,513** | 0,270 | 0,161 / **0,329** | 11,65 |

Có gợi ý (H1 G_final; QP = vn_test_quan_phuc):

| Gợi ý | vn_test hue_acc | QP hue_acc | QP green_acc |
|---|---|---|---|
| 0 | 0,570 | 0,513 | 0,270 |
| 1 / 3 / 10 đều | 0,571 / 0,572 / 0,580 | 0,513 / 0,516 / 0,529 | 0,270 / 0,269 / 0,268 |
| 1 / 3 vào vùng xanh | – | 0,514 / 0,513 | 0,273 / **0,275** |

- **Chế độ tự động đạt tiêu chí**: LPIPS +0,005 (< 0,01), hue_acc +0,036, FID như v2. Phần lợi có thể do G_final
  (v2 dùng G_best nhạt hơn – 0013 A2), không hẳn do gợi ý.
- **Gợi ý gần như không có tác dụng** (green_acc 0,270 → 0,275, mục tiêu ≥ 0,6). Chẩn đoán trên máy (16 ảnh quân phục,
  1 gợi ý xanh): sai lệch |ab dự đoán − ab gợi ý| trong bán kính 3 px giảm 16,2 → 9,7, nhưng ở 15 px chỉ 17,2 → 16,4,
  40 px 18,0 → 17,8. Trọng số lớp gợi ý không nhỏ (~3·10⁻²).
- Nguyên nhân: lớp gợi ý ở decoder /1 và /2 là **đường tắt** – cách rẻ nhất để giảm L1 là chép màu tại đúng ô gợi ý;
  ô gợi ý thu nhỏ bằng avg-pool còn bị pha loãng (ô 5 px ở /4 chỉ còn ~1/3 cường độ). Model không cần học lan màu.

## H2 – gợi ý vào encoder sâu (`hints: deep`, `vnc-hint-r2`)
- Bỏ toàn bộ lớp gợi ý ở /1, /2, /4; chỉ cộng vào l2 (/8), l3 (/16), l4 (/32). Gợi ý thu nhỏ bằng
  **trung bình có trọng số mask** (màu không bị pha loãng, mask nhị phân). Màu phải đi qua đặc trưng ngữ nghĩa
  rồi decoder (có skip L) căn theo biên → buộc lan màu theo vùng.
- 6+6 epoch (H1 4+4), còn lại như H1. Chấm như H1 + đo bán kính lan màu trên máy.

### Kết quả H2 (train 1,2 giờ, G_final; QP = quân phục)

Chế độ tự động (0 gợi ý):

| Model | vn_test LPIPS | vn_test hue_acc | QP hue_acc | QP green_acc | phim LPIPS / hue | COCO FID |
|---|---|---|---|---|---|---|
| v2 | 0,175 | 0,534 | 0,482 | 0,237 | 0,157 / 0,297 | 11,62 |
| H1 | 0,180 | **0,570** | **0,513** | 0,270 | 0,161 / 0,329 | 11,65 |
| H2 | 0,176 | 0,498 | 0,450 | 0,253 | 0,157 / 0,268 | **11,16** |

Có gợi ý (H2):

| Gợi ý | vn_test LPIPS / hue | QP hue / green | phim LPIPS / hue | trang phục green |
|---|---|---|---|---|
| 0 | 0,176 / 0,498 | 0,450 / 0,253 | 0,157 / 0,268 | 0,379 |
| 1 đều | 0,174 / 0,508 | 0,466 / 0,267 | 0,154 / 0,286 | – |
| 3 đều | 0,170 / 0,532 | 0,490 / 0,288 | 0,148 / 0,323 | – |
| 10 đều | **0,160 / 0,584** | **0,544** / 0,316 | **0,134 / 0,424** | – |
| 1 vào vùng xanh | – | 0,464 / 0,302 | – | 0,437 |
| 3 vào vùng xanh | – | 0,485 / **0,393** | – | **0,512** |

Bán kính lan màu (16 ảnh QP, 1 gợi ý xanh, |ab dự đoán − ab gợi ý|): 3 px 16,0 → 13,8; 15 px 17,1 → 14,6;
40 px 17,3 → 14,8. H1: 3 px 16,2 → 9,7 nhưng 15 px chỉ 17,2 → 16,4.

Nhận xét:
- **Gợi ý đã có tác dụng thật và lan theo vùng** (không còn đường tắt): 3 gợi ý xanh đưa green_acc QP 0,25 → 0,39,
  trang phục 0,38 → 0,51; 10 gợi ý đều giảm LPIPS phim 0,157 → 0,134. Mức lan còn yếu (ab chỉ dịch ~15% về phía gợi ý),
  chưa đạt mục tiêu 0,6.
- **Chế độ tự động kém đi**: hue_acc vn_test 0,498 (v2 0,534, H1 0,570) → **không đạt** tiêu chí −0,02.
  Nhiều khả năng do 50% batch có gợi ý kéo phần đặc trưng sâu về "chờ gợi ý"; COCO FID vẫn tốt (11,2).
- Cả hai vòng chỉ 1 fold × 1 seed.

## Kết luận tạm (dừng ở đây, 30/11)
- Dừng thử nghiệm model, chờ nhóm gán nhãn quân phục + thu thêm ảnh (dữ liệu là nút thắt chính – 0013).
- Khi có dữ liệu mới, ứng viên tiếp theo:
  1. H2 với tỉ lệ 0 gợi ý cao hơn (p0 0,7) và/hoặc lặp ảnh quân phục sạch → giữ chế độ tự động;
  2. gợi ý vào cả /4 (mask-normalized) để lan mạnh hơn nhưng vẫn tránh đường tắt /1–/2;
  3. lan màu cổ điển (Levin 2004) từ điểm gợi ý thành vùng trước khi đưa vào G.
- Model tự động tốt nhất hiện tại trên ảnh chụp: **H1 G_final** (hue_acc cao nhất, FID như v2), cần xác nhận thêm seed.
