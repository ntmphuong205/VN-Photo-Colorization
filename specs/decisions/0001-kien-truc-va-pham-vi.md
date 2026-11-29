# 0001 – Kiến trúc 2 stage và phạm vi thí nghiệm

- Ngày: 2026-11-19
- Trạng thái: **Đã chốt** (nhóm đồng ý theo báo cáo tư vấn kiến trúc)
- Nguồn: tài liệu "Tư vấn kiến trúc: Phục hồi và tô màu ảnh lịch sử Việt Nam"
  (https://claude.ai/artifact/RjMbVpmyEK2REnrL3NHTFf)

## Bối cảnh

Đề cương gốc (`docs/de-cuong.docx`) chỉ dự đoán kênh màu `ab` từ kênh sáng `L`.
Khi đó kênh L bị hỏng (xước, nhiễu, mờ) được ghép nguyên vào ảnh đầu ra, nên phần
"phục hồi" trong tên đề tài không có thành phần nào thực hiện.

## Quyết định

1. **Kiến trúc 2 stage**
   - Stage R (Restoration): L hỏng → L sạch. U-Net/NAFNet nhỏ, 1→1 kênh, loss L1 + perceptual, không GAN.
   - Stage C (Colorization): L → ab. Các colorizer hoán đổi được: pix2pix gốc, pix2pix cải tiến, DDColor / DDColor-VN, DeOldify.
   - Ghép: upsample ab lên kích thước gốc, ghép với L sạch full-res, Lab → sRGB.
   - Stage C vẫn train có degradation augmentation (p ≈ 0.5) để chịu phần hư hỏng R bỏ sót.
2. **Không gian màu**: Lab. Chuẩn hoá `L/50 − 1`, `ab/110`.
3. **Độ phân giải**: train 256×256. Suy luận 256 hoặc 512, ghép ab đã upsample với L full-res. Mọi mô hình đánh giá cùng độ phân giải.
4. **Ablation 2 trục**
   - Trục A (kiến trúc/loss, train COCO, L sạch): A0 pix2pix gốc (2 seed) → A1 + ResNet34 pretrained + warm-up L1 → A2 + perceptual → A3 + colorfulness → A4 + spectral norm trên D (2 seed). A5 self-attention là tuỳ chọn.
   - Trục B (dữ liệu, trên cấu hình tốt nhất của A): {L sạch, degradation-aware} × {chỉ COCO, + fine-tune VN}.
   - Bảng 2×2: {có/không stage R} × {C train sạch / degradation-aware}.
   - Mỗi run có ngân sách cố định (số iteration, batch size).
5. **Encoder**: ResNet34. Bỏ ResNet18.
6. **Dữ liệu**
   - COCO: 20k ảnh train2017 (seed cố định, lọc ảnh vốn đã xám) + 5k val2017 làm test.
   - ViCoW: chia **theo phim**, không dùng split ngẫu nhiên chính thức. Leave-one-film-out (LOFO) 4 fold cho các mô hình cuối.
   - Tập test xuống cấp sinh **một lần** với seed cố định, lưu ra đĩa.
   - Ảnh lịch sử thật: chỉ dùng cho demo, user study, phân tích định tính.
7. **Metric**: PSNR/SSIM (không phải metric chính cho màu), PSNR-L/SSIM-L cho stage R, LPIPS, FID **chỉ trên COCO val 5k**, KID cho ViCoW, ΔCF (chính) và CF, params/FPS, user study, khoảng tin cậy bootstrap.
8. **DDColor**: bản tiny. Tuần 1 kiểm tra có trọng số discriminator không để chọn chiến lược fine-tune.
9. **VLM**: chỉ làm VLM-judge trên 50 cặp user study (tuần 8). VLM → L-CAD chỉ pilot nếu qua cổng tuần 6.
10. **Bỏ**: chưng cất tri thức, ô mô tả màu trong demo (MVP), MLflow + GitHub Actions (dùng TensorBoard hoặc W&B).
11. **Hạ tầng**: train trên Kaggle (T4), checkpoint/resume định kỳ; dữ liệu lưu dưới dạng Kaggle Dataset/notebook output, không commit ảnh vào git.

## Hệ quả

- Thành viên 4 chuyển sang phụ trách stage R + bảng 2×2 + SN; VLM-judge giao thành viên 5.
- Đóng băng mô hình cuối tuần 6; user study bắt đầu tuần 7.

## Còn mở

- Hạn nộp cuối kỳ chính xác.
- Giấy phép ViCoW: bản Mendeley ghi CC BY 4.0 (theo đề cương), bản mirror trên Kaggle ghi Apache-2.0 – cần xác nhận khi viết báo cáo.
