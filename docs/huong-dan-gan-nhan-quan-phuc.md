# Hướng dẫn: gán nhãn nhóm quân phục và thu thêm ảnh bộ đội

Bối cảnh (chi tiết: `specs/decisions/0013`, `0014`): model tô màu quân phục bộ đội thành đỏ/nâu/xanh lam.
Nguyên nhân chính là dữ liệu. Trong 429 ảnh "quân phục" dùng để train:
- khoảng 1/3 gần như **không có quân phục xanh** (hải quân áo trắng, hiện vật bảo tàng, quan chức mặc vest…),
- 19% lấy từ DVIDS (kho ảnh quân đội Mỹ), có lẫn ảnh máy bay, lễ đón ở sân bay,
- pixel quân phục xanh chỉ chiếm ~0,1% toàn bộ dữ liệu train.

Có 2 việc, làm độc lập, mỗi việc một người là đủ.

---

## Việc 1 – Gán nhãn 533 ảnh quân phục (~30–45 phút)

File: `data/labels/quan_phuc_labels.csv` (mở bằng Excel/Google Sheets, giữ mã hoá UTF-8).

1. Tải dataset gốc `hienminhpham/vnc-vn-color-raw` (đã share cho tài khoản team) hoặc mở trên Kaggle.
   Đường dẫn từng ảnh ở cột `raw_path`.
2. Với mỗi dòng, xem ảnh và điền **cột `nhan`** bằng đúng **một** mã dưới đây (chữ thường, không dấu):

   | Mã | Khi nào dùng |
   |---|---|
   | `bodoi_oliu` | Bộ đội Việt Nam mặc quân phục xanh ô liu / xanh lá (kể cả mũ cối, mũ mềm xanh) là chủ thể chính |
   | `ranri` | Quân phục rằn ri (camo) là chủ thể chính |
   | `haiquan_trang` | Hải quân / lễ phục trắng |
   | `canhsat_kaki` | Công an, CSGT, quân phục vàng kaki hoặc xanh cảnh sát |
   | `lephuc_khac` | Lễ phục, quân phục màu khác (đỏ nghi lễ, xanh dương không quân…) |
   | `nhieu_loai` | Có nhiều loại quân phục, không loại nào chiếm ưu thế |
   | `khong_phai` | Không có quân phục rõ ràng (máy bay, hiện vật, người mặc vest, phong cảnh…) |
   | `nuoc_ngoai` | Quân phục nước ngoài là chủ thể chính |

3. Cột `ghi_chu` (không bắt buộc): ghi ngắn nếu ảnh có vấn đề – `to_mau` (ảnh đã tô màu / chỉnh màu mạnh),
   `watermark_lon`, `trung` (trùng gần như y hệt ảnh khác), `den_trang`.
4. Cột `pct_xanh` là % pixel xanh lá đo tự động – **chỉ để tham khảo**, đừng gán nhãn theo nó
   (quân phục tối màu hoặc ở xa có thể ra 0%, cảnh cây cỏ có thể ra cao).
5. Không sửa các cột khác, không thêm/xoá dòng. Xong thì commit file lên repo (message: `Label uniform images`).

Mẹo: lọc theo cột `group` để xem các ảnh cùng buổi chụp liền nhau – thường cùng nhãn.

---

## Việc 2 – Thu thêm ~500 ảnh bộ đội quân phục ô liu (1–2 ngày)

Mục tiêu: tăng mạnh số ảnh **bộ đội Việt Nam mặc quân phục xanh ô liu / mũ cối**, chụp gần hoặc trung cảnh.

**Tiêu chí ảnh hợp lệ** (giống đợt trước, xem `specs/decisions/0009`):
- Ảnh **màu thật** (không phải ảnh đen trắng đã tô màu, không filter/chỉnh màu mạnh), cạnh ngắn ≥ 512 px.
- Quân phục chiếm phần đáng kể của ảnh (người ở trung cảnh/cận cảnh, không phải đám đông tí hon).
- Đa dạng: huấn luyện, diễu binh, đời thường, cứu hộ, nhiều điều kiện ánh sáng; cả ảnh cũ (thập niên 1980–2000) nếu có.
- **Không** lấy ảnh hoặc frame từ 4 phim trong bộ ViCoW (dùng làm tập test).

**Nguồn gợi ý**: qdnd.vn (Báo Quân đội nhân dân – đã lấy được 148 ảnh tốt), Wikimedia Commons
(category "Military of Vietnam", "People's Army of Vietnam"), vnexpress/tuoitre (mục quân sự).
Ảnh báo chí ghi license `press-copyright` → chỉ dùng train nội bộ, không đưa vào báo cáo/demo.

**Định dạng nộp** (giống `manifest_all.csv` của dataset hiện tại):
- Ảnh đặt trong `quan_phuc/`, tên `<mã người>_<số>.jpg`, ví dụ `tv2_0001.jpg`.
- File `manifest.csv`: `member,file,category,source_url,license,author,group,year,note,split`
  - `category` = `quan_phuc`; `group` = mã buổi chụp/bài báo (ảnh cùng bài báo → cùng group);
  - `split` để trống.
- Gửi người phụ trách dữ liệu để gộp vào dataset Kaggle (bản mới của `vnc-vn-color-raw`).

Sau khi có Việc 1 và/hoặc Việc 2, chạy lại `vnc-prepare-vn` rồi fine-tune (người phụ trách model làm).
