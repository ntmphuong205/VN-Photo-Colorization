# Hướng dẫn chạy `thu_thap_anh.py`

Script tự tìm và tải **ảnh màu chụp thật** về Việt Nam từ Wikimedia Commons (và Pexels nếu có key), lọc theo file "Yêu cầu thu thập ảnh màu Việt Nam", rồi xếp ảnh vào đúng thư mục và ghi `manifest.csv` đúng mẫu.
Script **không tạo ảnh và không sửa ảnh**: file được lưu nguyên bản như khi tải về.

## 1. Cài đặt (một lần)

Cần Python 3.8 trở lên.

```
pip install pillow numpy
```

## 2. Chạy

```
python scripts/thu_thap_anh.py --member tv3 --contact email_cua_ban@gmail.com
```

- `--member`: mã thành viên của bạn (tên file sẽ là `tv3_0001.jpg`, `tv3_0002.jpg`...).
- `--contact`: email của bạn. Wikimedia yêu cầu mỗi chương trình tải ảnh ghi email liên hệ, thiếu thì dễ bị chặn.

Kết quả nằm trong `vn-color/tv3/`, đúng cấu trúc nhóm yêu cầu:

```
vn-color/tv3/
  quan_phuc/tv3_0001.jpg ...
  trang_phuc/...
  manifest.csv          <- nộp file này
  review.html           <- mở bằng trình duyệt để duyệt ảnh
  _loai_bo.log          <- ảnh nào bị loại, vì sao
  _chi_tiet_nguon.csv   <- license gốc, kích thước, cảnh báo của từng ảnh
  _state.json           <- để chạy tiếp lần sau (không xoá)
```

Script chạy khá lâu (vài giờ cho cả 2.200 ảnh) vì phải chờ giữa các lần tải để không bị chặn. **Dừng giữa chừng cũng không sao** (Ctrl+C): chạy lại đúng lệnh cũ là nó làm tiếp, không tải trùng.

### Nếu 6 người cùng chạy

Mỗi người chạy một phần để không ai trùng ảnh với ai, và giảm chỉ tiêu cho phù hợp:

```
python scripts/thu_thap_anh.py --member tv1 --contact ... --parts 6 --part 1 --scale 0.17
python scripts/thu_thap_anh.py --member tv2 --contact ... --parts 6 --part 2 --scale 0.17
...
```

`--scale 0.17` nghĩa là mỗi người lấy khoảng 1/6 chỉ tiêu.

### Chỉ làm vài nhóm

```
python scripts/thu_thap_anh.py --member tv3 --contact ... --only quan_phuc,do_vat_xua
```

### Thêm Pexels (không bắt buộc)

Đăng ký key miễn phí tại https://www.pexels.com/api/, rồi thêm `--pexels-key KEY_CUA_BAN`. Pexels chỉ dùng cho trang phục, nông thôn, con người, phố cổ, và mỗi nhóm lấy từ Pexels tối đa 30% chỉ tiêu (ảnh Pexels hay bị chỉnh màu nên để ít).

## 3. Script tự loại những gì

| Điều kiện trong file yêu cầu | Script làm gì |
|---|---|
| Ảnh màu thật, không tô màu, không AI | Bỏ ảnh có chữ "colorized", "tô màu", "AI-generated", "Midjourney"... trong tên, mô tả hoặc category; bỏ tranh vẽ, ảnh render |
| Không đen trắng, không sepia, không filter một màu | Đo màu trực tiếp trên ảnh: loại ảnh xám, ảnh ngả một màu (sepia, tint xanh, tint vàng) |
| Cạnh ngắn ≥ 512 px | Loại ảnh nhỏ hơn (đổi bằng `--min-side`) |
| Không poster, ảnh ghép, chụp màn hình, ảnh báo in | Loại theo từ khoá (poster, collage, screenshot, postcard, newspaper...) |
| Không lấy 4 phim ViCoW | Loại ảnh có tên 4 phim |
| Rõ bản quyền | Chỉ nhận CC BY, CC BY-SA, CC0, public domain; bỏ NC, ND và license không rõ |
| Nguồn cấm | Bỏ Flickr manhhai, TTXVN, ảnh từ báo chí, Getty/Reuters/AP...; bỏ ảnh NARA và Unsplash vì script tự động của nhóm đã lấy |
| Không nội dung nhạy cảm | Bỏ ảnh có chữ thi thể, nạn nhân, thương vong, thảm sát, chất độc da cam... |
| Không trùng | Bỏ ảnh trùng hệt và ảnh gần giống nhau |
| Chia train/test theo group | Cột `group` = tác giả + ngày chụp; mỗi group tối đa 25 ảnh để dữ liệu đa dạng |

Ảnh hợp với nhiều nhóm được xếp vào **nhóm ưu tiên cao nhất**, đúng như file yêu cầu (ví dụ ảnh bộ đội ở phố cổ vào `quan_phuc`).

Bộ lọc màu đã được thử: ảnh thật tông ấm (mèo cam, tách cà phê, xe máy đỏ) vẫn được giữ; chính các ảnh đó sau khi đổi sang sepia, tint xanh hoặc xám thì đều bị loại.

## 4. Duyệt bằng mắt (bắt buộc)

Máy **không** nhận ra được mọi thứ, nhất là watermark nhỏ, filter màu nhẹ, ảnh chụp lại tấm ảnh treo trong bảo tàng, hay ảnh cũ bị tô màu mà người đăng không ghi. Vì vậy:

1. Mở `vn-color/tv3/review.html` bằng Chrome/Firefox.
2. Ảnh có nhãn vàng là ảnh script nghi ngờ, nên xem kỹ trước. Tick "chỉ ảnh có cảnh báo" để lọc riêng:
   - *ảnh cũ: xem kỹ có bị tô màu*: ảnh trước 1990
   - *từ Flickr: xem người đăng có phải tác giả*: bấm "nguồn" để kiểm tra
   - *màu đơn điệu*, *có thể mờ*, *Pexels: xem có filter màu mạnh*
3. Bấm vào ảnh muốn loại (viền đỏ), rồi bấm **Tải rejects.txt**.
4. Chạy:
   ```
   python scripts/thu_thap_anh.py --member tv3 --apply-rejects rejects.txt
   ```
   Ảnh bị loại chuyển vào `_bi_loai/` và bị xoá khỏi `manifest.csv`.
5. Chạy lại lệnh thu thập để bù số ảnh bị loại (những ảnh đã loại sẽ không bị tải lại).

## 5. Nộp

Chép thư mục `vn-color/tv3/` lên Google Drive chung. **Chỉ cần các thư mục ảnh và `manifest.csv`**; các file bắt đầu bằng `_` và `review.html` là để bạn dùng, không cần nộp (nếu nộp thì nhớ xoá thư mục `_bi_loai/`).

## Lưu ý

- `manifest.csv` có đúng 8 cột theo mẫu. License ghi kèm phiên bản, ví dụ `CC-BY-2.0`, `CC-BY-SA-3.0`. CC0 được ghi là `public-domain` cho khớp danh sách trong file yêu cầu; license gốc chính xác của từng ảnh nằm trong `_chi_tiet_nguon.csv`.
- Ảnh CC BY và CC BY-SA bắt buộc ghi tên tác giả khi dùng. Cột `author` đã có sẵn để nhóm đưa vào báo cáo.
- Script không thay được nguồn tốt nhất mà file yêu cầu nêu: **tự chụp ở bảo tàng** (quân phục, đồ vật xưa). Ví dụ category chính "Vietnam People's Army" trên Commons chỉ có 62 file, nên nhóm `quan_phuc` có thể không đủ 500 ảnh. Phần thiếu nên bù bằng ảnh tự chụp.
