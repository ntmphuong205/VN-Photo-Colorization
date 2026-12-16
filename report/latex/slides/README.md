# Slide thuyết trình (LaTeX Beamer) – VN Photo Colorization

Mã nguồn LaTeX của slide; bản PDF là `report/slides.pdf`. Slide 16:9, giao diện HUST, tiếng Anh, có các slide "Background" giải thích kiến thức và slide dự phòng (B1–B5) sau slide Thank you.

## Biên dịch
- **Overleaf**: nén thư mục này thành zip → New Project → Upload Project. File `latexmkrc` chọn sẵn **XeLaTeX**; nếu báo lỗi, vào Menu → Compiler chọn XeLaTeX hoặc pdfLaTeX.
- **Máy cá nhân** (TeX Live/MacTeX): `latexmk main.tex` (dùng XeLaTeX nhờ `latexmkrc`), hoặc chạy `xelatex main.tex` / `pdflatex main.tex` 2 lần.

## Cấu trúc
- `main.tex` – toàn bộ slide; bảng dùng booktabs, sơ đồ vẽ bằng TikZ
- `latexmkrc` – cấu hình để latexmk và Overleaf dùng XeLaTeX
- `figures/` – hình và biểu đồ; `bg_title.png`, `bg_content.png` là nền HUST; `figures/visual/` – các dải ảnh so sánh

Số liệu lấy từ báo cáo (`report/latex/bao-cao-1-cot/`).
