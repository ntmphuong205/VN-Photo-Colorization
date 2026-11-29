# 0008 – Fine-tune A2 trên ảnh Việt Nam (A2-VN)

- Ngày: 2026-11-23
- Trạng thái: **Kết quả đo** (`nguynthkimchi/vnc-ftvn-a2` v1, T4, 4 fold ≈ 1,8 giờ train)
- Code: `scripts/train_pix2pix.py` (`--init`, `--fold`, `G_best.pt`), `configs/ft_vn_a2.yaml`, `kaggle/kernels/finetune_vn.py`

## Vì sao

Theo 0003 và 0007, mọi model train trên COCO đều tô sai đồ vật đặc thù Việt Nam: quân phục xanh lá bị tô thành
xanh dương, tím hoặc xám, và màu phim trầm bị tô quá rực. Cách rẻ nhất, nhắm đúng nguyên nhân, là cho model xem ảnh Việt Nam. Thêm VLM để sau (cổng tuần 6, 0001).

## Cách làm

| Mục | Chọn | Lý do |
|---|---|---|
| Điểm xuất phát | `a2_perceptual_s1/ckpt_last.pt`, nạp **cả G và D** | D đã biết phân biệt màu thật/giả nên không cần warm-up D |
| Dữ liệu | ViCoW chia theo phim (LOFO, `splits/vicow_folds.json`): train trên 3 phim, val 10% của chính 3 phim đó, test trên phim thứ 4 | Không rò rỉ. Đo được khả năng tổng quát sang **phim chưa thấy**, gần với ảnh lịch sử thật |
| Learning rate | 2e-5 (bằng 1/10 lúc train COCO), 10 epoch giữ nguyên rồi 10 epoch giảm dần | Mỗi fold chỉ có 1,1–1,5 nghìn frame. LR nhỏ giúp tránh quên kiến thức COCO và tránh học thuộc |
| Loss | Giữ nguyên A2: L1 ×100 + perceptual ×45 + GAN | Chỉ đổi dữ liệu để so sánh sạch với A2 |
| Chọn checkpoint | `G_best` theo val L1(ab) của fold (kể cả epoch "-1" là model gốc), báo cáo thêm `G_final` | Dừng sớm khi bắt đầu học thuộc. Nếu fine-tune không giúp, G_best chính là A2 |
| Đánh giá | Phim test của fold (sạch và xuống cấp) + COCO test của từng fold | So với A2 chưa fine-tune trên cùng frame (0007); COCO dùng để đo mức "quên" |

Ước tính: khoảng 70–95 iteration/epoch, tức khoảng 35 phút mỗi fold. Tổng khoảng 3 giờ GPU tính cả chấm điểm.

## Rủi ro và cách đọc kết quả

- **Thắng LPIPS vì nhạt màu.** Phim Việt trầm màu, nên model có thể chỉ học cách "tô nhạt" để được điểm, giống A4. Phải xem kèm CF và ảnh (đặc biệt là quân phục).
- **Màu phim ≠ màu lịch sử.** Ground truth là màu đã chỉnh trong phim. Kết luận cuối vẫn cần user study.
- **Chỉ 1 seed** vì quota. Nếu chênh lệch so với A2 nằm sát ngưỡng nhiễu (ViCoW LPIPS ~0,01–0,018) thì chạy thêm seed.

## Kết quả (dữ liệu gốc `outputs/ftvn_a2/`, ảnh `outputs/compare_ftvn.jpg`, không commit)

ViCoW: mỗi phim được chấm bằng model của fold giữ phim đó ra. Số liệu là LPIPS ↓ / CF (CF của GT ghi trong ngoặc ở hàng tiêu đề).

| Model | video1 (17,2) | video2 (29,5) | video3 (22,8) | video4 (24,7) | TB LPIPS | TB CF |
|---|---|---|---|---|---|---|
| Ảnh xám | 0,164 | 0,193 | 0,168 | 0,167 | 0,173 | 0 |
| A2 (COCO) | 0,217 / 31 | 0,237 / 43 | 0,228 / 37 | 0,217 / 44 | 0,224 | 38,2 |
| A4 (COCO) | **0,143** / 19 | 0,189 / 26 | 0,179 / 23 | 0,159 / 27 | **0,164** | 23,2 |
| DDColor-tiny | 0,203 / 34 | 0,226 / 42 | 0,210 / 37 | 0,210 / 52 | 0,212 | 40,7 |
| **A2-VN (G_best)** | 0,192 / 17 | **0,177** / 22 | **0,154** / 19 | **0,147** / 21 | 0,173 | 19,8 |

- Đầu vào xuống cấp: A2 0,524 → A2-VN 0,505 (ảnh xám 0,506, A4 0,493).
- **Mức quên trên COCO** (G_best của 4 fold): LPIPS 0,168 → 0,195–0,220; FID 10,1 → 24–29; CF 39,5 → 14–22.
- Train: val L1 giảm từ 0,09–0,11 (model gốc) xuống 0,041–0,054. Val lấy từ chính các phim train (frame gần giống nhau)
  nên con số này lạc quan. G_best gần như trùng với G_final, phải dựa vào kết quả trên phim test.

## Nhận định

1. **Fine-tune có tác dụng lớn trên phim Việt chưa thấy.**
   - LPIPS giảm 0,224 → 0,173 (−0,05, gấp khoảng 3 lần ngưỡng nhiễu seed). CF 38 → 20, sát GT.
   - Thắng ảnh xám trên 3/4 phim. Thắng A4 trên video2, video3, video4. Thua A4 trên video1, phim trầm nhất (CF 17).
2. **Model học "tông màu phim" chứ chưa học "màu đồ vật".**
   - Ảnh: hết lỗi quân phục xanh dương/tím, và có tông vàng kem, xanh xám như phim Việt.
   - Nhưng **quân phục vẫn chưa xanh lá** (chỉ xám ngả ô-liu).
   - Khả năng cao là do 3 phim train có ít cảnh quân phục. Đây là giới hạn của dữ liệu, không phải của phương pháp.
     → Ảnh màu Việt Nam do nhóm thu thập (quân phục, cờ, áo dài, phố cũ) là yếu tố quyết định.
3. **Quên COCO nặng** (FID 10 → 24–29, ảnh nhạt hẳn). Chấp nhận được nếu chỉ tô ảnh Việt, nhưng cho thấy model
   "đổi bảng màu" chứ không "học thêm".
4. Cẩn thận: trung bình LPIPS của A2-VN chỉ **bằng** ảnh xám. LPIPS ưu tiên màu nhạt (đúng bài học ở 0006).
   Vì vậy A2-VN chỉ nên được coi là tốt hơn A2 nhờ **cả** LPIPS, CF khớp GT **và** ảnh, chứ không nhờ một con số.

## Việc tiếp theo đề xuất

- **A2-VN + trộn COCO** (ví dụ 50% mỗi batch) để giảm quên, có thể giữ màu đồ vật tốt hơn. Tốn khoảng 2 giờ GPU.
- **DDColor-VN** cùng các fold để so công bằng.
- Nhóm thu thập ảnh màu Việt Nam có quân phục và đồ vật đặc trưng. Nếu sau đó vẫn sai màu đồ vật thì mở cổng CLIP (tuần 6).
