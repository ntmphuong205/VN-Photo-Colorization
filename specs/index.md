# Specs – Phục hồi và tô màu ảnh lịch sử Việt Nam

Đề tài capstone DL: *Restoring and Colorizing Vietnamese Historical Photographs with Adapted Conditional GANs*.

- Đề cương gốc: `docs/de-cuong.docx`
- Paper baseline: `docs/references/pix2pix_cvpr2017.pdf`
- Báo cáo tư vấn kiến trúc: https://claude.ai/artifact/RjMbVpmyEK2REnrL3NHTFf

## Quyết định

| # | File | Nội dung | Trạng thái |
|---|---|---|---|
| 0001 | [decisions/0001-kien-truc-va-pham-vi.md](decisions/0001-kien-truc-va-pham-vi.md) | Kiến trúc 2 stage (R + C), Lab, ablation 2 trục, dữ liệu, metric, VLM | Đã chốt |
| 0002 | [decisions/0002-luu-tru-du-lieu.md](decisions/0002-luu-tru-du-lieu.md) | Lưu dữ liệu trên Kaggle, định dạng, chia tập | Đã chốt |
| 0003 | [decisions/0003-baseline-ddcolor-va-vram.md](decisions/0003-baseline-ddcolor-va-vram.md) | Kết quả baseline DDColor gốc, VRAM, chiến lược fine-tune DDColor-VN | Kết quả đo |
| 0004 | [decisions/0004-ngan-sach-train-pix2pix.md](decisions/0004-ngan-sach-train-pix2pix.md) | Ngân sách train pix2pix: 10 epoch/run (~3,9 giờ T4), cố định cho trục A | Đã chốt |
| 0005 | [decisions/0005-ket-qua-a0-pix2pix.md](decisions/0005-ket-qua-a0-pix2pix.md) | Kết quả A0 pix2pix 2 seed, so với DDColor, ngưỡng nhiễu seed | Kết quả đo |
| 0006 | [decisions/0006-ket-qua-ablation-a1-a4.md](decisions/0006-ket-qua-ablation-a1-a4.md) | Ablation A1–A4 seed 1: A1, A2 có tác dụng; A3 không; A4 thắng LPIPS nhưng nhạt màu | Kết quả đo |
| 0007 | [decisions/0007-chon-pix2pix-tot-nhat.md](decisions/0007-chon-pix2pix-tot-nhat.md) | Seed 2 + A2+SN: chọn A2 làm pix2pix tốt nhất; SN không giúp, hiệu ứng A4 do bỏ BN trong D | Đã chốt |
| 0008 | [decisions/0008-fine-tune-vn-pix2pix.md](decisions/0008-fine-tune-vn-pix2pix.md) | Fine-tune A2 trên ViCoW theo fold LOFO: init G+D, lr 2e-5, 20 epoch, G_best theo val | Kết quả đo |
| 0009 | [decisions/0009-nguon-anh-mau-viet-nam.md](decisions/0009-nguon-anh-mau-viet-nam.md) | Nguồn ảnh màu VN bổ sung: EVJVQA, OpenViIC/KTVIC, Unsplash, NARA, Texas Tech; tiêu chí và kế hoạch | Đề xuất |
| 0010 | [decisions/0010-du-lieu-anh-mau-vn-nhom-thu-thap.md](decisions/0010-du-lieu-anh-mau-vn-nhom-thu-thap.md) | Dữ liệu ảnh màu VN nhóm thu thập (`hienminhpham/vnc-vn-color-raw`): chia theo group, tập test VN theo category, license press | Đã chốt |
| 0011 | [decisions/0011-a2-vn-v2-tron-coco.md](decisions/0011-a2-vn-v2-tron-coco.md) | A2-VN v2: ViCoW fold + vn_train + trộn COCO 50%, 3+3 epoch; chấm vn_test theo category. Kết quả: hết quên COCO (FID 10,3), tốt nhất trên ảnh VN, nhưng quân phục vẫn chưa xanh lá | Kết quả đo |
| 0012 | [decisions/0012-sua-mau-do-vat.md](decisions/0012-sua-mau-do-vat.md) | Sửa màu đồ vật: metric hue_acc/green_acc; C1 L1 cân bằng lại, C2 head phân loại ab; tiêu chí đủ tốt | Đang chạy |
| 0013 | [decisions/0013-ra-soat-pipeline.md](decisions/0013-ra-soat-pipeline.md) | Rà soát pipeline: lỗi suy luận ép vuông (đã sửa), chọn G_best thiên vị ảnh nhạt, dữ liệu quân phục ít tín hiệu + nhiễu nhãn | Đang sửa |
| 0014 | [decisions/0014-to-mau-co-goi-y.md](decisions/0014-to-mau-co-goi-y.md) | Tô màu có gợi ý (Zhang 2017): H1 gợi ý không lan; H2 (gợi ý vào encoder sâu) lan được nhưng chế độ tự động kém đi | Tạm dừng chờ dữ liệu mới |
| 0015 | [decisions/0015-du-lieu-sach-v3-va-mat-na-quan-phuc.md](decisions/0015-du-lieu-sach-v3-va-mat-na-quan-phuc.md) | Dữ liệu sạch v2 + EMA + aug nhẹ + lặp ×2 `bodoi_oliu` sạch + mặt nạ đo 35 ảnh quân phục: `mask_green_acc` 0,115 → 0,419 (EMA) / 0,471 (final), COCO FID 10,75, GAN ổn định | Kết quả đo |
| 0016 | [decisions/0016-stage-r-va-bang-2x2-truc-b.md](decisions/0016-stage-r-va-bang-2x2-truc-b.md) | Stage R (NAFNet 7,75M, không GAN) + Bảng 2×2 Trục B: COCO degraded FID 50,49 → 39,32, LPIPS 0,468 → 0,367, ViCoW LPIPS 0,495 → 0,316; ảnh sạch không tụt (`R+C_clean` FID 11,02, `mask_green` 0,419) | Kết quả đo |
| 0017 | [decisions/0017-hint-h3-cross-attention.md](decisions/0017-hint-h3-cross-attention.md) | Hint H3 & **H3b (`attn_spatial` + unhinted anchor)**: 0 gợi ý giữ 100% `v3oliu2x` (FID 10,75); H3b sửa dứt điểm lỗi nhợt da mặt/nền của H3 (`1g` CF `20,2 → 30,3`, `hue +0,078`, `LPIPS 0,188 → 0,177`), giữ `3g` `mask_green 0,706`, phim `10u` LPIPS `0,077` / `hue 0,790` → **chọn H3b** | Đã chốt |
| 0018 | [decisions/0018-ddcolor-vn.md](decisions/0018-ddcolor-vn.md) | Đối chiếu DDColor-VN (55M, fine-tune cùng tập sạch): khử ảo giác xanh/hồng & đạt COCO FID 9,87 / ViCoW LPIPS 0,148 nhưng tụt độ rực màu mạnh (`CF 29`, `mask_green 0,074–0,091`) do L1 lấn GAN; `v3oliu2x` (24,5M) nhanh hơn 6×, rực khớp GT (`ΔCF 9,0`), `mask_green` cao gấp 4,6× (`0,419`) và hỗ trợ Stage R + Hint H3 | Kết quả đo |
| 0019 | [decisions/0019-v4-clip-context.md](decisions/0019-v4-clip-context.md) | **A2-VN v4 (`v4_clip` + `v4_h3b` CHỐT)**: VLM CLIP ViT-B/16 + Self-Attention `/8` + Hint H3b (`109 MB`) — **tự động `k=0` đạt `bodoi_oliu mask_green 0,602/0,618`** (vượt `≥ 0,60`, gấp ~7× DDColor-VN, thắng 7/7 nhóm VN, ViCoW LPIPS `0,162`), **1 chấm xanh `0,681`**, **3 chấm xanh `0,790`** (`m_de 8,74`, giữ da mặt/nền ấm), phim `10u` LPIPS `0,077` → **chốt triển khai** | Đã chốt |
| 0020 | [decisions/0020-degradation-v2-va-hybrid.md](decisions/0020-degradation-v2-va-hybrid.md) | Degradation v2 (vân giấy/halftone/watermark) + R_v2/C_deg_v2: print_v2 PSNR-L +1,3 dB, hue 0,408 → 0,504, không tụt ảnh sạch; đối đầu v4 cùng benchmark → **chốt HYBRID `R_v2 + G_v4_h3b`** (ảnh sạch bằng v4, ảnh in LPIPS 0,399 → 0,322); thêm antibleed hậu xử lý | Đã chốt |
