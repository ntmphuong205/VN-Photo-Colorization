# 0002 – Lưu trữ và chuẩn bị dữ liệu

- Ngày: 2026-11-19
- Trạng thái: **Đã chốt**

## Quyết định

1. **Kaggle là nơi lưu chính.** Không tải COCO đầy đủ (~27 GB) về máy cá nhân.
   - COCO: dùng Kaggle Dataset có sẵn `awsaf49/coco-2017-dataset`.
   - ViCoW: dùng bản mirror `rhythmgc/vietnamfilmframe` (đã chia thư mục theo phim:
     `Color_image/VIDEO{1..4}_<tên phim>/frame_XXXX.jpg`).
   - Tiền xử lý chạy bằng Kaggle notebook (CPU), kết quả là notebook output, được
     gắn làm input cho các notebook train.
2. **Định dạng đã xử lý**: ảnh RGB, JPEG quality 95 **không subsampling màu (4:4:4)**
   để không làm sai lệch kênh màu – vốn là đáp án model phải học. Chuyển Lab lúc train.
   - COCO: resize cạnh ngắn 256 rồi center-crop 256×256.
   - ViCoW: resize cạnh ngắn 256 (giữ tỉ lệ 16:9) – train random-crop 256; bản gốc
     1280×720 giữ nguyên trên Kaggle cho đánh giá full-res.
3. **Git chỉ chứa code và danh sách file** (`data/splits/*.txt`). `data/` khác bị `.gitignore`.
4. **Máy cá nhân** chỉ giữ mẫu nhỏ (`coco128` + vài chục frame ViCoW) để viết và debug code.
5. **Seed cố định** (`2026`) cho chọn ảnh COCO, chia tập và sinh tập test xuống cấp.

## Kết quả chạy (2026-11-21, Kaggle `lilearn004205/vnc-prepare-data` v1, ~20 phút CPU)

| Tập | Số ảnh | Dung lượng |
|---|---|---|
| COCO train | 20.000 (bỏ 889 ảnh xám trong 20.989 đã duyệt) | 815 MB |
| COCO test (val2017) | 4.794 (bỏ 206 ảnh xám) | 196 MB |
| ViCoW (4 phim, 256 cạnh ngắn) | 700 / 535 / 225 / 436 = 1.896 | 88 MB |
| Test xuống cấp (COCO test + toàn bộ ViCoW) | 6.690 PNG | 311 MB |
| **Tổng** | | **1,41 GB** |

Fold LOFO (train / val / test): video1 1077/119/700 · video2 1225/136/535 · video3 1504/167/225 · video4 1314/146/436.
Đã kiểm tra: không frame nào của phim test lọt vào train/val.

## Lưu ý vận hành

- Output >30k file khiến API `kaggle kernels output` bị rate-limit (429) ngay cả với `--file-pattern`,
  vì vẫn phải liệt kê toàn bộ file. **Không tải output này về máy**; notebook train gắn nó làm input.
  Để lấy file nhỏ (splits, báo cáo) dùng kernel `vnc-data-summary`.
- Không poll trạng thái kernel dày hơn 3 phút/lần.
- Ngưỡng lọc ảnh xám (chroma < 3) loại ~4% ảnh COCO; nhiều khả năng gồm cả ảnh màu rất nhạt
  (đêm, tuyết, sương mù). Chấp nhận: các ảnh này hầu như không dạy được gì về màu.
