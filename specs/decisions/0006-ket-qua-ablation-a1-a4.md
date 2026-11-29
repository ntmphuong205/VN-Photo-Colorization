# 0006 – Kết quả ablation A1–A4 (seed 1)

- Ngày: 2026-11-22
- Trạng thái: **Kết quả đo** – đã chọn ứng viên ở decision 0007
- Kaggle (tài khoản team): `nguynthkimchi/vnc-a12-pix2pix`, `nguynthkimchi/vnc-a34-pix2pix`, T4
- Dữ liệu gốc: `outputs/a12|a34/bench/results.json`, log `outputs/a12|a34/runs/*/log.jsonl`,
  ảnh `outputs/compare_ablation_A0_A4.jpg` (không commit)

## Bảng chính (đầu vào sạch; ViCoW = trung bình 4 phim theo số frame)

| Dòng | COCO LPIPS ↓ | COCO FID ↓ | COCO ΔCF ↓ | CF dự đoán (GT 43,6) | ViCoW LPIPS ↓ | ViCoW ΔCF ↓ | Giờ train | s/ảnh | Tham số G |
|---|---|---|---|---|---|---|---|---|---|
| Ảnh xám | 0,230 | 32,7 | 43,5 | 0,1 | 0,173 | 23,0 | – | 0,008 | – |
| A0 s1 / s2 | 0,192 / 0,193 | 18,4 / 20,8 | 20,9 / 24,2 | 25,4 / 21,1 | 0,211 / 0,200 | 10,1 / 10,5 | 4,0 | 0,017 | 54,4M |
| A1 +ResNet34 +warm-up | 0,187 | 13,8 | 15,9 | 39,6 | 0,214 | 13,5 | 1,9 | 0,027 | 24,5M |
| A2 +perceptual | **0,168** | **10,1** | **14,9** | 39,5 | 0,224 | 17,0 | 3,1 | 0,021 | 24,5M |
| A3 +colorfulness | 0,175 | 10,4 | 15,3 | 44,1 | 0,231 | 19,9 | 3,1 | 0,025 | 24,5M |
| A4 +spectral norm D | **0,153** | 12,4 | 19,7 | 26,4 | **0,164** | **8,0** | 3,1 | 0,022 | 24,5M |
| DDColor-tiny | 0,152 | 10,6 | 12,5 | 42,6 | 0,212 | 19,4 | – | 0,142 | 55,0M |
| DDColor-large | 0,138 | 9,2 | 11,2 | 42,2 | 0,194 | 15,5 | – | 0,284 | 227,9M |

Đầu vào xuống cấp: COCO LPIPS 0,463–0,483 cho mọi dòng A; ViCoW 0,493 (A4) – 0,528 (A0). Không model nào chịu được ảnh hỏng → stage R vẫn cần.

Ngưỡng nhiễu seed (decision 0005): COCO LPIPS 0,001 · FID 2,4 · ΔCF 3,3 · ViCoW LPIPS ~0,01–0,018.

## Đọc từng bước

- **A1 (+ResNet34, warm-up)** – có tác dụng thật: FID 19,6 (TB A0) → 13,8 và ΔCF 22,6 → 15,9 (đều vượt ngưỡng);
  **sửa được lỗi nhạt màu** (CF 23 → 40). LPIPS COCO chỉ nhích 0,192 → 0,187. Ảnh: rực hơn nhưng
  **loang lổ** (mảng xanh lá trên tường, mảng đỏ trên mặt người). Train nhanh gấp 2 (batch 16, G nhỏ hơn một nửa).
- **A2 (+perceptual)** – có tác dụng thật trên COCO: LPIPS −0,019, FID −3,7 → **FID 10,1 ngang DDColor-tiny (10,6)**
  với G nhỏ hơn và nhanh hơn ~7 lần. Ảnh sạch, đều màu hơn A1. Trên ViCoW LPIPS kém đi (0,214 → 0,224, sát ngưỡng nhiễu).
- **A3 (+colorfulness)** – **không có lợi**: CF khớp GT (44,1 vs 43,6) nhưng LPIPS +0,007, FID +0,3, ΔCF +0,4 –
  đều trong/sát ngưỡng nhiễu; ảnh có thêm vệt vàng. Kết quả âm hợp lệ: A2 đã đủ rực, ép thêm độ rực không giúp.
- **A4 (+spectral norm, bỏ BN trong D)** – **LPIPS tốt nhất trong mọi model trên ViCoW (0,164, lần đầu thắng ảnh xám:
  3/4 phim)** và COCO 0,153 ≈ DDColor-tiny. NHƯNG ảnh **nhạt, xám** (CF 26; con gấu gần như trắng xám) và FID xấu đi
  (10,4 → 12,4), ΔCF xấu đi (15,3 → 19,7).
  Giải thích khả dĩ: SN làm D yếu đi → thành phần GAN đẩy ít → G quay về "màu trung bình an toàn" mà L1/LPIPS ưa.
  Val L1 cũng cho thấy: A1–A3 nhảy vọt khi bật GAN ở epoch 2 (0,085 → 0,105–0,117) và không hồi lại; A4 không nhảy.
  **Gây nhiễu (confound):** A4 đổi 2 thứ cùng lúc (thêm SN **và** bỏ BatchNorm trong D).

## Bài học về metric

LPIPS thưởng màu "an toàn" (nhạt) – đúng bẫy đã thấy ở ảnh xám trên ViCoW. FID/ΔCF thưởng màu đủ rực.
A2 và A4 thắng theo hai thước đo trái ngược nhau → **không thể chọn "tốt nhất" chỉ bằng một metric**;
cần đọc cùng ảnh và user study.

## Chưa chốt – việc cần làm trước khi chọn pix2pix tốt nhất

1. Seed 2 cho **A2** và **A4** (hai ứng viên) – mọi chênh lệch A2↔A4 hiện chỉ dựa trên 1 seed.
2. Tách confound của A4: run **A2 + SN (giữ BN trong D)** – vừa trả lời "SN có tác dụng không" vừa bỏ A3 (không có lợi).
3. Tiêu chí chọn: ưu tiên **FID + ảnh** trên COCO val/test và LPIPS trên ViCoW, báo cáo cả hai; quyết định cuối theo user study.
