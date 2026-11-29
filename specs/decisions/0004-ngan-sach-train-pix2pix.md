# 0004 – Ngân sách train pix2pix (A0 và các dòng ablation)

- Ngày: 2026-11-21
- Trạng thái: **Đã chốt**

## Số đo (Kaggle `vnc-a0-timing`, Tesla T4, batch 1, 3.000 iteration)

- Tốc độ: **14,1 it/s** → 1 epoch (19.800 ảnh) ≈ **23,4 phút** (+ ~10 giây val).
- G 54,4M tham số, D (PatchGAN 70×70) 2,77M.
- Sau 3k iteration: val L1(ab) 0,108; ảnh ra nâu nhạt, có đốm xanh nhỏ – đúng lỗi "tô nhạt" của paper (Hình 8).

## Quyết định

- **Mỗi run = 10 epoch (5 epoch LR không đổi + 5 epoch LR giảm tuyến tính) ≈ 198k iteration ≈ 3,9 giờ T4.**
- Ngân sách này **giữ cố định cho mọi dòng trục A** (A0–A4) để so sánh công bằng.
- A0 chạy 2 seed (1, 2) tuần tự trong cùng một phiên Kaggle + benchmark ngay sau đó (~8,5 giờ).

## Lý do

- Repo gốc mặc định 100 + 100 epoch cho tập nhỏ (vài trăm ảnh); với 20k ảnh, 10 epoch đã là ~200k bước cập nhật.
- 20 epoch (7,8 giờ/run) × 7 run trục A ≈ 55 giờ – vượt quota một tài khoản (~30 giờ/tuần) trong tuần 2–4.
- 10 epoch × 7 run ≈ 27 giờ – vừa trong 3 tuần, còn chỗ cho DDColor-VN và stage R.

## Hạn chế cần ghi trong báo cáo

- Paper train tô màu trên ImageNet đầy đủ; A0 ở đây dùng 20k ảnh COCO và 10 epoch → kém hơn paper là dự kiến.
- Nếu đường val L1 của A0 còn giảm rõ ở epoch cuối, ghi nhận là chưa hội tụ hoàn toàn.

## Số đo A1 / A4 (Kaggle `vnc-a14-timing`, T4, batch 16, 400 iteration – đều trong warm-up nên chưa tính D)

| Config | Tham số G | Ước tính / epoch (1.237 it) | 10 epoch |
|---|---|---|---|
| A1 ResNet34-UNet | 24,5M | ~7 phút | ~1,3 giờ (+10–20% khi bật D) |
| A4 (+perceptual +CF +SN) | 24,5M | ~15 phút | ~2,5 giờ (+10–20%) |

VGG perceptual gần như nhân đôi thời gian. Sau 400 it, val L1(ab): A1 0,087 vs A0 0,108 sau 3.000 it.

**Lịch A1–A4 (tài khoản team `nguynthkimchi`, ~30 giờ/tuần):** 2 kernel chạy song song,
mỗi kernel ≤ 11 giờ: (A1, A2) và (A3, A4) + benchmark; A4 seed 2 chạy sau. Tổng ≈ 12–14 giờ GPU.
