# 0010 – Dữ liệu ảnh màu Việt Nam do nhóm thu thập (vnc-vn-color-raw)

Ngày: 2026-11-29 · Trạng thái: Đã chốt

## Bối cảnh
A2-VN (0008) học được tông màu phim Việt nhưng quân phục chưa ra xanh lá vì thiếu dữ liệu.
Nhóm đã thu thập ảnh theo yêu cầu ở 0009 và đưa lên Kaggle.

## Dữ liệu
- Dataset riêng tư `hienminhpham/vnc-vn-color-raw` (do thành viên tạo, share cho tài khoản team `nguynthkimchi`).
- 2.359 ảnh, 1.086 group, 7 category: quan_phuc 534, do_vat_xua 374, trang_phuc 360, nong_thon 327,
  pho_kien_truc 324, con_nguoi 260, co_bieu_tuong 180.
- Nguồn chủ yếu Wikimedia Commons (1.868); báo chí VN ~320; DVIDS 151.
- 317 ảnh `press-copyright` (188 trong quan_phuc). Ảnh quân phục phần lớn chụp 2000–2020s.

## Quyết định
1. **Chia theo group**, không theo ảnh: train ~78% / val ~6% / test ~16%, cân đối theo category
   (group nhiều category xếp theo category đa số). Seed 2026. Dòng `split=train` bị ép vào train.
   Với seed 2026: train 1.831 / val 139 / test 389 ảnh; test quan_phuc 73 ảnh.
2. **Tập test VN** dùng để đo riêng "màu đồ vật/quân phục Việt Nam" (LPIPS, CF, và chấm theo category),
   tách khỏi phép đo LOFO trên 4 phim ViCoW. Có thêm bản xuống cấp cố định cho stage R.
3. Xử lý như các tập khác: cạnh ngắn 256, giữ tỉ lệ, JPEG q95 4:4:4. Ảnh trông xám (`is_grayscale`) bị loại.
4. **License**: ảnh `press-copyright` chỉ dùng train/đánh giá nội bộ. Output kernel để private.
   Hình minh hoạ trong báo cáo/demo chỉ lấy ảnh có cột `press=0` trong `splits/vn_meta.csv`.

## Thực hiện
- `scripts/prepare_vn.py`, `vnc.prep.group_split`, kernel `vnc-prepare-vn` (CPU, tài khoản team).
- Đầu ra: `vn/<category>/*.jpg`, `splits/vn_{train,val,test}.txt`, `splits/vn_test_<category>.txt`,
  `splits/vn_meta.csv`, `splits/vn_report.json`, `splits/vn_test_degraded.json`.

## Bước sau
Fine-tune A2 trên ViCoW (fold LOFO) + vn_train + trộn COCO; chấm trên phim giữ ra, vn_test (theo category) và COCO.
