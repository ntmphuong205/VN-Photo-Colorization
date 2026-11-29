# 0003 – Kết quả baseline DDColor gốc và VRAM fine-tune

- Ngày: 2026-11-21
- Trạng thái: **Kết quả đo** (Kaggle `lilearn004205/vnc-bench-baseline` v1, Tesla T4, ~2 giờ)
- Dữ liệu gốc: `outputs/bench_baseline/out/results.json` (không commit), ảnh so sánh `outputs/bench_baseline/compare_clean.jpg`

## Kết quả chính (trung bình; ViCoW = 4 phim gộp theo số frame)

| Model | Tập | Đầu vào | PSNR | LPIPS ↓ | ΔCF ↓ | CF dự đoán / gốc | FID ↓ |
|---|---|---|---|---|---|---|---|
| Ảnh xám | COCO | sạch | 22,25 | 0,230 | 43,5 | 0,1 / 43,6 | 32,7 |
| DDColor-tiny | COCO | sạch | 22,82 | 0,152 | 12,5 | 42,6 / 43,6 | 10,6 |
| DDColor-large | COCO | sạch | 23,34 | 0,139 | 11,2 | 42,3 / 43,6 | 9,2 |
| DDColor-tiny | COCO | xuống cấp | 16,54 | 0,476 | 17,7 | 41,0 / 43,6 | 52,7 |
| DDColor-large | COCO | xuống cấp | 16,91 | 0,469 | 16,2 | 36,7 / 43,6 | 49,2 |

ViCoW, đầu vào sạch, theo phim (LPIPS ↓ — xám / tiny / large; CF gốc → CF large):

| Phim | LPIPS xám | LPIPS tiny | LPIPS large | CF gốc | CF large |
|---|---|---|---|---|---|
| video1 Những người viết huyền thoại | 0,164 | 0,203 | 0,185 | 17,2 | 31,2 |
| video2 Vào Nam ra Bắc | 0,193 | 0,226 | 0,217 | 29,5 | 40,4 |
| video3 Mùi cỏ cháy | 0,168 | 0,210 | 0,182 | 22,8 | 32,4 |
| video4 Hà Nội 12 ngày đêm | 0,167 | 0,210 | 0,188 | 24,7 | 46,6 |

FID không báo trên ViCoW (n < 2000). KID có trong `results.json`.

## Nhận định

1. **Khoảng cách miền là có thật và đo được.** Trên COCO, DDColor tốt hơn hẳn ảnh xám (LPIPS 0,14 vs 0,23).
   Trên ViCoW, DDColor gốc **thua cả ảnh xám** về LPIPS ở cả 4 phim. Nguyên nhân chính: phim Việt có
   màu trầm (CF 17–30), DDColor tô rực gấp ~1,5–2 lần (CF 31–47) và sai vật thể đặc thù
   (quân phục xanh lá → tím/xanh dương, tường gạch → vàng cam).
   → Đây là động lực trực tiếp cho DDColor-VN và fine-tune VN.
2. Cẩn trọng khi diễn giải: ground truth ViCoW là màu điện ảnh đã chỉnh. "Thua ảnh xám" một phần do
   phân phối màu của phim, không chỉ do màu sai. Cần user study trên ảnh lịch sử thật để kết luận.
3. **Xuống cấp phá hỏng mọi model**: LPIPS COCO 0,14 → 0,47; FID 9 → 49; PSNR-L ~20 dB vì kênh L hỏng
   được giữ nguyên. Xác nhận cần stage R (decision 0001).
4. PSNR không phân biệt được chất lượng màu (ảnh xám 22,3 vs DDColor-tiny 22,8). Metric chính: LPIPS, ΔCF, FID/KID.
5. Thời gian (end-to-end gồm chuyển màu CPU, ảnh 256): tiny 0,14 s/ảnh, large 0,28 s/ảnh trên T4.
   Số tham số: tiny 55,0M, large 227,9M.

## VRAM fine-tune DDColor-tiny (chỉ generator, AdamW, AMP, T4 15,6 GB)

| Độ phân giải | batch 2 | batch 4 | batch 8 | batch 16 |
|---|---|---|---|---|
| 256 | 1,6 GB | 2,9 GB | 4,7 GB | 8,3 GB |
| 512 | 4,6 GB | 8,1 GB | OOM | OOM |

Chưa tính discriminator và VGG perceptual. **Checkpoint DDColor công khai chỉ có generator
(442 key, 55,05M tham số), không có discriminator.**

## Quyết định

- DDColor-VN fine-tune ở **256×256, batch 8** (còn ~10 GB cho D + VGG); 512 chỉ khả thi batch 2 + gradient accumulation.
- Vì không có D pretrained: giai đoạn 1 đóng băng G, train D (DynamicUNetDiscriminator) ~2k iteration;
  giai đoạn 2 train chung với trọng số GAN nhỏ. Phương án dự phòng: chỉ L1 + perceptual.
- Dùng DDColor-large làm mốc so sánh chính (tốt nhất), DDColor-tiny là điểm xuất phát fine-tune.
