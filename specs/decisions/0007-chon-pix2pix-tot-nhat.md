# 0007 – Chọn "pix2pix tốt nhất": A2 (ResNet34 U-Net + warm-up + perceptual)

- Ngày: 2026-11-23
- Trạng thái: **Đã chốt** (có thể xem lại sau user study)
- Kaggle (team): `nguynthkimchi/vnc-seed2-pix2pix` (A2 s2, A4 s2), `nguynthkimchi/vnc-a2sn-pix2pix` (A2+SN s1)
- Dữ liệu gốc: `outputs/seed2|a2sn/bench/results.json`, `outputs/*/runs/*/log.jsonl`,
  ảnh `outputs/compare_candidates.jpg` (không commit)

## Bảng (đầu vào sạch; ViCoW = trung bình 4 phim theo số frame)

| Run | COCO LPIPS ↓ | COCO FID ↓ | COCO ΔCF ↓ | CF (GT 43,6) | ViCoW LPIPS ↓ | ViCoW ΔCF ↓ | ViCoW CF (GT ~23) |
|---|---|---|---|---|---|---|---|
| Ảnh xám | 0,230 | 32,7 | 43,5 | 0,1 | 0,173 | 23,0 | 0 |
| A2 s1 / s2 | 0,168 / 0,168 | 10,1 / 10,3 | 14,9 / 15,3 | 39,5 / 39,6 | 0,224 / 0,234 | 17,0 / 20,0 | 38 / 41 |
| A2 + SN (giữ BN) | 0,171 | 10,6 | 15,0 | 40,8 | 0,222 | 17,3 | 38 |
| A4 s1 / s2 | 0,153 / 0,153 | 12,4 / 12,1 | 19,7 / 19,4 | 26,4 / 27,0 | 0,164 / 0,174 | 8,0 / 8,4 | 23 / 26 |
| DDColor-tiny | 0,152 | 10,6 | 12,5 | 42,6 | 0,212 | 19,4 | – |

Đầu vào xuống cấp: mọi run vẫn sụp (COCO LPIPS 0,46–0,47, ViCoW 0,49–0,52) → stage R vẫn cần.

## Trả lời 3 câu hỏi

1. **Kết quả có lặp lại qua seed không?** Có, và rất ổn định trên COCO:
   - A2: LPIPS chênh 0,000, FID chênh 0,2.
   - A4: LPIPS chênh 0,000, FID chênh 0,3.
   - Hai mức trên đều nhỏ hơn nhiều so với nhiễu seed của A0 (LPIPS 0,001, FID 2,4).
   - Trên ViCoW chênh khoảng 0,01, nằm trong ngưỡng nhiễu.
   - → A2 > A1 > A0 và tính chất "A4 nhạt nhưng LPIPS tốt" đều là thật.
2. **Spectral norm tự nó có giúp không?** **Không.**
   - A2+SN ≈ A2 trên mọi metric: LPIPS +0,003, FID +0,5, ViCoW −0,002, đều trong ngưỡng nhiễu.
   - Val L1 vẫn nhảy khi bật GAN (0,086 → 0,107), giống hệt A2.
   - Ảnh cũng giống A2, thêm vài mảng vàng cam.
3. **Vậy hiệu ứng của A4 từ đâu?**
   - Từ việc **bỏ BatchNorm trong D** (A4 còn có colorfulness loss của A3, nhưng A3 tự nó gần như không đổi gì so với A2).
   - Chưa tách riêng "bỏ BN" bằng một run riêng vì không cần cho quyết định, ghi lại là hạn chế.
   - Khi D không còn BN, G không bị đẩy ra khỏi "màu trung bình an toàn": val L1 không nhảy, ảnh nhạt.

## Đọc ảnh (`outputs/compare_candidates.jpg`)

- COCO: A2 cho màu gỗ, cỏ, tường gần GT hơn. A4 nhạt hơn. Cả hai đều tô con gấu nâu thành xám trắng.
- ViCoW: **không model nào đoán đúng quân phục xanh lá Việt Nam**.
  - A2 tô thành xanh dương/tím.
  - A4 tô thành xám nâu.
  - Đây là khoảng cách miền (COCO không có quân phục Việt Nam). Fine-tune trên ảnh Việt Nam phải giải quyết việc này, metric trên COCO không phản ánh được.
- A4 thắng LPIPS trên ViCoW chủ yếu vì gần ảnh xám:
  - A4 s2 (0,174) ≈ ảnh xám (0,173).
  - CF của A4 trùng CF của phim Việt trầm màu, chứ không phải vì tô đúng.

## Quyết định

**"pix2pix tốt nhất" = A2** (`configs/a2_perceptual.yaml`). Đây là điểm xuất phát cho fine-tune trên ảnh Việt Nam (A-VN).

Lý do:
- Tô màu đúng nghĩa: FID 10,1–10,3, ngang DDColor-tiny (10,6), trong khi G nhỏ hơn 2 lần và nhanh hơn khoảng 6 lần. Ổn định qua 2 seed.
- Chuỗi ablation sạch: mỗi bước chỉ đổi một thứ, và đã kiểm chứng bằng seed.
- Fine-tune Việt Nam cần một model đã biết tô màu, để chỉ phải học lại *bảng màu* (quân phục xanh lá, phim trầm màu).
  - Xuất phát từ A4 (đã quen tô gần xám) có nguy cơ model học "giữ xám" vì LPIPS ưu tiên điều đó.
- A3, A4, A2+SN **giữ trong báo cáo** như kết quả âm và bài học về metric: LPIPS ưu tiên màu nhạt, SN không giúp, BN trong D quan trọng.

Không chọn A4 làm model chính, nhưng sẽ **đưa A4 vào user study** cùng A2 và DDColor để kiểm tra xem người xem có thích màu "an toàn" hơn không.

## Việc tiếp theo

1. Fine-tune A2 trên dữ liệu Việt Nam (ViCoW theo fold LOFO, cùng ảnh màu Việt Nam nhóm thu thập):
   - Learning rate nhỏ.
   - Chọn epoch bằng val của fold.
2. DDColor-VN theo chiến lược trong 0003.
3. Stage R và bảng 2×2.
