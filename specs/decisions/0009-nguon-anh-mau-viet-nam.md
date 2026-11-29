# 0009 – Nguồn ảnh màu Việt Nam bổ sung

- Ngày: 2026-11-23
- Trạng thái: **Đề xuất**. Chưa tải; số lượng thực tế và license cần kiểm tra khi tải.
- Bối cảnh: 0008 cho thấy fine-tune học được tông màu phim nhưng **không học được màu đồ vật** (quân phục xanh lá),
  do ViCoW chỉ có 4 phim. Cần thêm ảnh **màu thật** có nội dung Việt Nam.

## Tiêu chí

1. Là **ảnh màu thật**. Loại ảnh đã được tô màu (vd bộ ảnh Võ An Ninh tô màu): dùng làm GT sẽ dạy model bắt chước model khác.
2. License cho phép dùng cho nghiên cứu (lý tưởng là public domain hoặc CC). Ghi nguồn cho từng ảnh.
3. Nội dung gần ảnh lịch sử: người, quân phục, phố cũ, nông thôn, áo dài, cờ.
4. Không trùng với 4 phim ViCoW, vì đó là tập test theo phim.

## Danh sách nguồn (ưu tiên giảm dần)

| # | Nguồn | Nội dung | Số lượng (ước tính) | License | Độ hợp |
|---|---|---|---|---|---|
| 1 | **UIT-EVJVQA** (HF `dinhanhx/evjvqa`) | Ảnh chụp tại Việt Nam: đời sống, phố, chợ | ~5.000 | Dataset nghiên cứu (cần đọc card) | Cao, hiện đại |
| 2 | **UIT-OpenViIC**, **KTVIC** | Cảnh phức tạp ở VN (OpenViIC crawl Google/Bing); KTVIC đời sống (ảnh có thể trùng EVJVQA) | ~9.000 + ~4.300 | Nghiên cứu; ảnh crawl nên bản quyền gốc không rõ → chỉ dùng train, không phát hành lại | Cao, hiện đại |
| 3 | **Unsplash Lite**, lọc `photo_location_country = Vietnam` | Ảnh chụp chất lượng cao | Chưa biết (25k ảnh toàn cầu, VN có thể vài trăm) | Unsplash Dataset License, cho phép thương mại | Trung bình |
| 4 | **NARA / USMC ảnh màu 1962–1975** (Commons, Fold3 "Vietnam War Marine Corps (Color)") | Ảnh màu thời chiến: lính, dân thường, làng, phố | ~5.000 bản ghi (Fold3) | Ảnh của chính phủ Mỹ = public domain | **Rất cao về thời đại**, nhưng góc nhìn phía Mỹ, ít quân phục QĐND |
| 5 | **Virtual Vietnam Archive (Texas Tech)**: các bộ slide màu (Marsh 692, Cistaro >900, Reed ~500, Cotton ~80) | Slide màu 1962–1970 | Vài nghìn | Theo từng bộ; tải được phần không có bản quyền | Rất cao về thời đại |
| 6 | **YFCC100M / Country211** lọc VN | Ảnh Flickr gắn GPS tại VN | Country211: 300/nước; YFCC đầy đủ có thể nhiều nghìn | CC theo từng ảnh | Trung bình; tải nặng (11–15 GB) |
| 7 | Album Flickr manhhai (ảnh xưa VN) | Ảnh 1950–1975, có cả màu | Nhiều nghìn | **Không rõ**: người đăng không phải tác giả | Cao, nhưng rủi ro bản quyền. Chỉ dùng tham khảo hoặc user study, không train |

Không dùng: ảnh từ các bài báo (Saigoneer, Business Insider…), ảnh đã tô màu, ảnh TTXVN hoặc ảnh báo chí có bản quyền.

## Kế hoạch đề xuất

1. **Đợt 1 (nhanh, license rõ):** EVJVQA + Unsplash Lite (VN) + ảnh màu NARA trên Commons.
   - Mục tiêu khoảng 5–8 nghìn ảnh.
   - Chạy qua `prep.py`: lọc ảnh xám (`is_grayscale`), loại trùng (pHash), resize về 256 cạnh ngắn, lưu JPEG q95 4:4:4.
   - Thực hiện bằng một kernel Kaggle mới (`vnc-prepare-vn`), không tải về máy.
2. **Đợt 2:** slide màu Texas Tech và OpenViIC/KTVIC nếu đợt 1 chưa đủ đa dạng.
3. **Phân công nhóm:** 1–2 người gán nhãn nhẹ cho ảnh có quân phục/áo dài/cờ, để báo cáo riêng "màu đồ vật đặc thù".
   - Dùng VLM lọc sơ bộ cũng được (đúng vai trò "công cụ" trong 0001), nhưng người phải kiểm tra lại.
4. **Train:** fine-tune A2 trên ViCoW (fold) + ảnh VN mới + một phần COCO (giảm quên, xem 0008).
   - Đánh giá vẫn trên phim giữ ra theo LOFO.
   - Thêm một tập test nhỏ là ảnh NARA giữ riêng.

## Nguồn tra cứu

- ViCoW: https://data.mendeley.com/datasets/m5zmrr564v/1
- EVJVQA: https://arxiv.org/abs/2302.11752, https://huggingface.co/datasets/dinhanhx/evjvqa
- KTVIC: https://arxiv.org/abs/2401.08100 · UIT-OpenViIC: https://arxiv.org/abs/2305.04166
- Unsplash Lite: https://github.com/unsplash/datasets, https://unsplash.com/data
- NARA USMC màu 1962–1975: https://www.fold3.com/publication/458 · Commons: https://commons.wikimedia.org/wiki/Category:Vietnam_War
- Virtual Vietnam Archive: https://www.vietnam.ttu.edu/virtualarchive/ (vd https://vva.vietnam.ttu.edu/repositories/2/resources/2472)
- Country211 (YFCC100M): https://huggingface.co/spaces/cvlab/zero123-live/raw/main/CLIP/data/country211.md

## Yêu cầu giao cho nhóm (23/11)

Tài liệu chi tiết cho thành viên: https://claude.ai/artifact/Mnd5eJ2JWybLj1nmocetbc
- Tiêu chí ảnh hợp lệ.
- Chỉ tiêu khoảng 2.200 ảnh làm tay, ưu tiên quân phục 500 và đồ vật xưa 300.
- Danh sách nguồn: tự chụp ở bảo tàng là nguồn tốt nhất.
- Mỗi người nộp `manifest.csv` có cột `group` để chia train/test theo nhóm ảnh.
- Nộp qua Google Drive chung. Người phụ trách dữ liệu gộp lại và đẩy lên dataset Kaggle riêng tư `nguynthkimchi/vnc-vn-color-raw` (thành viên không tự đẩy).
- Hạn đề xuất: nộp nửa chỉ tiêu sau 1 tuần.
