# Báo cáo 2 cột (LaTeX) – VN Photo Colorization

Mã nguồn LaTeX của báo cáo; bản PDF là `report/bao-cao-2-cot.pdf`. Bố cục theo template JST (A4, 2 cột, Times 10 pt), có trang bìa HUST/SoICT.

## Biên dịch
- **Overleaf**: nén thư mục này thành zip → New Project → Upload Project. Compiler: **pdfLaTeX**, Main document: `main.tex`.
- **Máy cá nhân** (TeX Live/MacTeX): `latexmk -pdf main.tex`, hoặc chạy `pdflatex main.tex` 2 lần.
- Tiếng Việt dùng gói `vntex` (font encoding T5), có sẵn trong TeX Live đầy đủ và trên Overleaf.

## Cấu trúc
- `main.tex` – preamble, trang bìa, tiêu đề và abstract
- `sections/01..08` – các mục; `sections/99-references.tex` – tài liệu tham khảo
- `figures/` – hình và biểu đồ; `figures/visual/` – các dải ảnh so sánh (xám | model | ảnh gốc)
- Sơ đồ kiến trúc, timeline và quy trình dữ liệu vẽ bằng TikZ/pgfplots, sửa trực tiếp trong file `.tex`

Số liệu thí nghiệm lấy từ `specs/decisions/` trong repo này.
