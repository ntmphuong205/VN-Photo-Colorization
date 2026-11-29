# 0005 – Kết quả A0 (pix2pix gốc, 2 seed)

- Ngày: 2026-11-22
- Trạng thái: **Kết quả đo** (Kaggle `lilearn004205/vnc-a0-pix2pix` v1, T4; mỗi seed 10 epoch ≈ 4,0 giờ)
- Dữ liệu gốc: `outputs/a0/bench/results.json`, log `outputs/a0/runs/a0_s{1,2}/log.jsonl`,
  ảnh so sánh `outputs/a0/compare_a0_ddcolor.jpg` (không commit)

## Train

- Cả 2 seed chạy trọn 10 epoch (198k iteration), ~23,9 phút/epoch.
- Val L1(ab): seed 1 0,104 → 0,096; seed 2 0,113 → 0,098. Đi ngang từ epoch ~5 (dao động ±0,005 do dropout lúc val)
  → 10 epoch là đủ cho cấu hình này; thêm epoch khó cải thiện nhiều.

## Kết quả (đầu vào sạch)

| Model | COCO LPIPS ↓ | COCO FID ↓ | COCO ΔCF ↓ | ViCoW LPIPS ↓ (4 phim) | ViCoW ΔCF ↓ (4 phim) | s/ảnh (T4, end-to-end) |
|---|---|---|---|---|---|---|
| Ảnh xám | 0,230 | 32,7 | 43,5 | 0,164–0,193 | 17,1–29,4 | 0,008 |
| **A0 seed 1** | 0,192 | 18,4 | 20,9 | 0,189–0,244 | 9,1–10,9 | 0,018 |
| **A0 seed 2** | 0,193 | 20,8 | 24,2 | 0,182–0,226 | 9,8–11,5 | 0,018 |
| DDColor-tiny | 0,152 | 10,6 | 12,5 | 0,203–0,226 | 15,4–27,6 | 0,14 |
| DDColor-large | 0,138 | 9,2 | 11,2 | 0,182–0,217 | 11,8–22,2 | 0,28 |

CF ground truth: COCO 43,6; ViCoW 17,2 / 29,5 / 22,8 / 24,7. CF của A0: COCO 21–25, ViCoW 24–33.

Đầu vào xuống cấp (COCO): LPIPS A0 0,478/0,483 vs DDColor-large 0,469; FID 55/58 vs 49. Mọi model đều sụp ~0,47–0,54.

## Nhận định

1. **A0 nằm giữa ảnh xám và DDColor trên COCO**: LPIPS 0,19 (xám 0,23, DDColor 0,14), FID 18–21 (DDColor 9–11).
   Khoảng cách tới DDColor là phần mà các cải tiến A1–A4 cần thu hẹp.
2. **Lỗi nhạt màu của paper (Hình 8) tái hiện rõ**: CF dự đoán trên COCO chỉ 21–25 so với 43,6 → ΔCF 21–24 (DDColor 11–12).
3. **Cẩn thận với ΔCF trên ViCoW**: A0 có ΔCF tốt nhất (9–11) nhưng ảnh cho thấy màu loang lổ, sai vật thể
   (quân phục → nâu hồng, lá → đỏ). ΔCF chỉ đo *mức* rực, không đo *đúng* màu – A0 "trúng" vì phim Việt trầm màu.
   Phải đọc ΔCF cùng LPIPS và ảnh. Ghi vào phần phân tích lỗi của báo cáo.
4. **Nhiễu giữa 2 seed (dùng làm ngưỡng cho ablation)**:
   COCO LPIPS 0,001; COCO FID 2,4; COCO ΔCF 3,3; ViCoW LPIPS tới 0,018 (video2).
   → Một cải tiến chỉ được coi là có tác dụng nếu chênh lớn hơn các mức này (hoặc nhất quán trên nhiều tập).
   Khoảng tin cậy bootstrap theo ảnh (±0,002–0,007) **hẹp hơn** nhiễu giữa seed → không đủ để kết luận, cần seed.
5. **Tốc độ**: A0 nhanh hơn DDColor-tiny ~8 lần (0,018 vs 0,14 s/ảnh end-to-end), ít tham số tương đương (54,4M vs 55,0M).
