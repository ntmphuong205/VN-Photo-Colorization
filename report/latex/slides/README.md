# Slide thuyết trình 10 phút – VN Photo Colorization (LaTeX Beamer) – bản 3, không hint (15/12)

Bản 3 (15/12): bỏ hẳn phần gợi ý màu bằng click (hint H3b) theo quyết định của nhóm ngày 14/12. Hệ thống cuối là Stage R + Stage C v4 (CLIP + self-attention), chạy tự động. Bỏ 2 slide phần 6 (Click hints và Background về hint) và slide dự phòng H3 vs H3b; phần Results thành mục 6, phần Real photos/demo/conclusion thành mục 7; dự phòng còn B1–B5. Ô "0.790 với 3 click" ở slide Key results thay bằng "8 / 8 nhóm ảnh Việt Nam tăng hue accuracy với v4" (Bảng 11 của báo cáo). Biểu đồ độ chính xác quân phục, biểu đồ tốc độ và hình ảnh lưu trữ Bác Hồ đã bỏ phần hint. Bản 2 vẫn giữ nguyên ở thư mục `slide-moi-v2/`.


Bản 2 (13/12): viết lại câu chữ cho dễ hiểu, tiêu đề đánh số theo phần 1–8 (ví dụ "4  Stage C ...: ..."), thêm slide Key results, tách ảnh A0–A4 ra slide riêng, thêm cách dạy máy tô màu vào slide Data, sửa ký hiệu chỉ thị 𝟙. Bản 1 vẫn giữ nguyên ở thư mục `slide-moi/`.

Slide 16:9, giao diện HUST (nền đỏ/vàng giống slide mẫu pm25), tiếng Anh.
Slide Outline + 17 slide chính (khoảng 6–7 phút nói, còn 2 phút demo), 6 slide giải thích kiến thức có tiêu đề dạng "N  Background: ..." (đặt ngay sau slide liên quan, giữ hay bỏ tuỳ nhóm; không còn nhãn vàng), và 5 slide **BACKUP** (B1–B5) sau slide Thank you cho phần hỏi đáp. Muốn bỏ một slide background: xoá khối `\begin{frame}...\end{frame}` của slide đó.

## Biên dịch
- **Overleaf**: New Project → Upload Project → chọn `slide-moi-v3-khong-hint-overleaf.zip`. Không cần chỉnh gì: file `latexmkrc` trong zip bảo Overleaf dùng **XeLaTeX**. Nếu vẫn báo lỗi, vào Menu → Compiler chọn XeLaTeX (hoặc pdfLaTeX, `main.tex` chạy được cả hai).
- **Máy cá nhân** (TeX Live/MacTeX): `latexmk main.tex` (tự dùng XeLaTeX nhờ `latexmkrc`), hoặc `xelatex main.tex` / `pdflatex main.tex` chạy 2 lần.
- Font Latin Modern; với pdfLaTeX tiếng Việt dùng gói `vntex` (T5), có sẵn trên Overleaf.

## Bản PowerPoint
`VN_Photo_Colorization_slides_v3.pptx`: cùng nội dung, số liệu và hình với bản PDF, sửa trực tiếp được (bảng là bảng PowerPoint, sơ đồ là hình vẽ, chữ trong hộp văn bản). Nền HUST đặt trong layout của slide.

## Tệp
- `main.tex` – toàn bộ slide; bảng vẽ bằng booktabs, sơ đồ hệ thống vẽ bằng TikZ (sửa trực tiếp được).
- `main.pdf` – bản đã biên dịch.
- `script-10min.md` – lời thoại gợi ý + thời gian từng slide + người nói (theo phân công).
- `figures/` – hình lấy từ `bao-cao-2-cot/figures`; `bg_title.png`, `bg_content.png` là nền HUST lấy từ slide mẫu.

## Nguồn số liệu
Mọi con số chép từ báo cáo 2 cột (`bao-cao-2-cot-khong-hint/sections/*.tex`), vốn lấy từ `specs/decisions/0001–0019` và nhật ký nghiên cứu. Không có thí nghiệm degradation v2.
Slide demo chưa có ảnh chụp giao diện Gradio (repo chưa có ảnh chụp); có thể chèn thêm nếu muốn.
