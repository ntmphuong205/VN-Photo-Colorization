# 0013 – Rà soát toàn bộ pipeline (góc nhìn chuyên gia CV), nhất là tô màu quần áo

Ngày: 2026-11-30 · Trạng thái: Đã đo lại (A1, quét T); B chờ quyết định

Rà soát đường dữ liệu từ tiền xử lý → Dataset → model/loss → suy luận/chấm điểm, tìm chỗ lệch giữa lúc train và lúc test,
và kiểm chứng bằng số liệu khi có thể. Số liệu đo trên máy dùng checkpoint v2 fold video2
(`ftvn_a2mix_f1/G_best.pt`) và 56/73 ảnh `vn_test_quan_phuc` đã tải về.

## A. Lỗi quy trình (đã xác nhận)

### A1. Suy luận ép ảnh về 256×256 – lệch train/test [NGHIÊM TRỌNG, đã sửa]
- `Pix2PixPredictor.predict` resize mọi ảnh về `size×size`, **méo tỉ lệ khung hình**. Lúc train, model thấy
  ô vuông 256 cắt từ ảnh **giữ tỉ lệ** (cạnh ngắn 286). Lúc test, đồ vật vừa bị nén ngang vừa nhỏ hơn.
- Mức độ: 90% ảnh VN có tỉ lệ ≥ 1,3 (trung vị 1,5); frame ViCoW 455×256 (1,78) bị nén gần một nửa.
- Đo (v2, 56 ảnh quân phục):

  | Suy luận | LPIPS | hue_acc | green_acc |
  |---|---|---|---|
  | Ép vuông 256 (cũ) | 0,186 | 0,472 | 0,208 |
  | Giữ tỉ lệ, cạnh ngắn 256 | 0,180 | 0,489 | 0,224 |
  | **Giữ tỉ lệ, cạnh ngắn 286** | **0,177** | **0,488** | **0,229** |

  ViCoW (40 frame mẫu, video3 – nằm trong tập train của model này nên chỉ xem chiều hướng): LPIPS 0,157 → 0,128
  nhưng hue_acc 0,256 → 0,213 → cần đo đủ trên phim giữ ra.
- Sửa: `Pix2PixPredictor(resize="keep", short=286)` (chỉ cho G fully-convolutional `resnet34_unet`; A0 `unet_256`
  bắt buộc 256×256). `run_benchmark.py --resize keep --short 286`. Mọi số liệu ViCoW/VN của pix2pix trước đây
  đo bằng cách ép vuông → **so sánh tương đối vẫn công bằng** (mọi model cùng chịu), nhưng số tuyệt đối bị thiệt.
  DDColor giữ cách ép vuông 512 vì đó là pipeline gốc của tác giả.
- Kiểm chứng đầy đủ: kernel `vnc-rebench-r1` (chỉ chấm, không train).

### A2. Chọn G_best theo L1 val thiên vị ảnh nhạt [đã biết, chưa sửa]
- C2: G_best là epoch 0 (gần xám, CF 18). v1/v2 cũng dùng G_best → có thể đã chọn checkpoint nhạt hơn mức tốt nhất.
- Sửa đề xuất: chọn theo LPIPS + ΔCF trên val, hoặc dùng G_final với lịch lr giảm dần (đang có).

### A3. Kết luận vòng 1–3 (0012) chỉ dựa trên 1 fold × 1 seed [hạn chế]
- Ngưỡng nhiễu seed trên ViCoW là LPIPS 0,01–0,018 (0005). Chênh lệch nhỏ hơn mức này chỉ là gợi ý.

## B. Dữ liệu quân phục (nguyên nhân gốc của lỗi màu)

### B1. Tín hiệu "quân phục xanh" cực ít
- Trong 386 ảnh quân phục train đã tải: tỉ lệ pixel xanh lá mỗi ảnh có trung vị **5,4%**, trung bình 10,4%;
  **34% ảnh gần như không có xanh lá** (< 2%: kaki, trắng, cảnh sát, không phải quân phục).
- Sau khi trộn ViCoW + các nhóm VN khác + 50% COCO, pixel "quân phục xanh" chỉ còn ≈ 0,1% tổng pixel train.
  Lặp ảnh (C3/C4) tăng con số này nhưng cũng làm D học thuộc → GAN mất ổn định (0012 vòng 2).

### B2. Nhiễu nhãn trong nhóm quân phục
- 83/429 ảnh train (19%) từ DVIDS (kho ảnh quân đội Mỹ): phần lớn là quân nhân VN trong sự kiện chung,
  nhưng có ảnh máy bay C-130, quan chức mặc vest, lễ đón ở sân bay.
- "Quân phục" gồm nhiều màu đích khác nhau (ô liu bộ đội, kaki CSGT, trắng hải quân, rằn ri) → không có một
  "màu đúng" duy nhất; model khó học liên kết.

### B3. Nhỏ hơn
- Ảnh VN lưu cạnh ngắn 256 nhưng train phóng lên 286 rồi cắt → ảnh train mờ hơn ảnh test một chút.
- Ảnh báo chí có chỉnh màu, watermark góc ảnh.

## C. Mô hình / loss
- L1 + perceptual trên ab → lấy trung vị khi mơ hồ đỏ/xanh → tô theo prior COCO (0011).
- Head phân loại (0012): có GAN thì rực nhưng mất ổn định; không GAN thì nhạt (annealed mean T = 0,38 + L1).
  T là tham số **lúc giải mã**, đổi được không cần train → quét T = 0,2 / 0,1 trong `vnc-rebench-r1`.
- Độ phân giải 256: mũ cối/quân hàm trong ảnh rộng chỉ vài chục pixel, encoder ResNet34 khó nhận ra.
  DDColor dùng 512.

## D. Metric
- `green_acc` trộn cây cỏ (dễ) với quân phục (khó) → cần metric có **mặt nạ quân phục**
  (vd tự sinh bằng mô hình phân đoạn theo văn bản như CLIPSeg/SAM, kiểm tra tay ~50 ảnh).

## Kết quả chấm lại `vnc-rebench-r1` (fold video2, ~1,2 giờ GPU, không train)

Ép vuông → giữ tỉ lệ (cạnh ngắn 286). LPIPS ↓, hue_acc/green_acc ↑, CF so với GT.

| Model | Tập | LPIPS | hue_acc | green_acc | CF (GT) |
|---|---|---|---|---|---|
| v2 | vn_test | 0,182 → **0,175** | 0,514 → **0,534** | 0,398 → 0,413 | 41,9 → 39,2 (47,1) |
| v2 | quân phục | 0,189 → **0,178** | 0,456 → **0,482** | 0,203 → **0,237** | 37,9 → 35,9 (47,8) |
| C2 | vn_test | 0,189 → 0,178 | 0,519 → 0,534 | 0,481 → 0,478 | 43,1 → 41,4 |
| C2 | quân phục | 0,200 → 0,184 | 0,440 → 0,467 | 0,335 → 0,315 | 40,1 → 39,1 |
| A2 | vn_test | 0,196 → 0,199 | 0,429 → 0,471 | 0,347 → 0,367 | 38,4 → 42,9 |
| v2 | phim video2 | 0,196 → 0,157 | 0,376 → 0,297 | 0,451 → 0,363 | 34,9 → 20,9 (29,5) |

- **Ảnh chụp**: giữ tỉ lệ tốt hơn ở mọi model về hue_acc (+0,02 đến +0,07), LPIPS tốt hơn ở model đã fine-tune.
- **Phim 16:9**: LPIPS tốt hơn nhưng do ảnh nhạt đi (CF 35 → 21, GT 29), hue_acc giảm → không kết luận được.
- → **Chuẩn mới cho ảnh chụp (VN, ảnh lịch sử): suy luận giữ tỉ lệ, cạnh ngắn 286.** Phim: báo cáo cả hai.

Quét T giải mã (head phân loại):

| Model | T | hue_acc vn_test | green_acc quân phục | CF vn_test | COCO FID |
|---|---|---|---|---|---|
| C2 | 0,38 | **0,534** | 0,315 | 41,4 | 14,7 |
| C2 | 0,2 | 0,474 | **0,326** | **44,8** | 16,6 |
| C5 | 0,38 | 0,525 | 0,167 | 23,8 | 21,8 |
| C5 | 0,2 | 0,346 | 0,091 | 20,8 | 21,0 |
| C5 | 0,1 | 0,290 | 0,064 | 24,6 | 23,2 |

- Giảm T **không** làm C5 rực hơn mà còn nhạt và sai tông hơn: mode của phân phối thường là bin trung tính
  → model không GAN bản chất không tự tin về màu; không cứu được bằng chỉnh lúc giải mã. Giữ T = 0,38.

## Thứ tự sửa
1. ~~Chấm lại ép vuông/giữ tỉ lệ, quét T~~ – xong (trên).
2. ~~Đổi chuẩn đánh giá ảnh chụp sang giữ tỉ lệ~~ – áp dụng từ nay (`--resize keep --short 286`).
3. Làm sạch nhóm quân phục: bỏ ảnh không phải quân phục; tách tập "quân phục bộ đội VN" (ô liu) làm tập oversample.
4. Thử train/suy luận ở độ phân giải cao hơn (384) cho đồ vật nhỏ.
5. Metric có mặt nạ quân phục.
