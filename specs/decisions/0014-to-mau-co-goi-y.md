# 0014 – Tô màu có gợi ý (user hints) + làm sạch dữ liệu quân phục

Ngày: 2026-11-30 · Trạng thái: Đã duyệt, đang chạy thử 1 fold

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

## Kết quả
(đang chạy)
