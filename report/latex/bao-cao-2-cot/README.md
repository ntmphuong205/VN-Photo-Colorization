# Báo cáo 2 cột (LaTeX) – VN Photo Colorization – bản không hint (15/12)

Bản này bỏ hẳn phần gợi ý màu bằng click (hint H1/H2/H3/H3b) theo quyết định của nhóm ngày 14/12. Hệ thống cuối là Stage R + Stage C v4 (CLIP + self-attention), chạy tự động. Bản cũ có hint vẫn giữ nguyên ở thư mục `bao-cao-2-cot/`.

Những gì đã đổi so với bản cũ: tiêu đề, abstract, keywords, đóng góp, sơ đồ hệ thống và sơ đồ Stage C (bỏ nhánh hint), bỏ mục 4.4 và mục 6.x về hint (2 bảng, 2 hình, 1 biểu đồ), bỏ hàng H1 trong bảng v3 và cột H1 trong hình v3, bỏ hàng v4 + H3b trong bảng so sánh DDColor, biểu đồ độ chính xác quân phục và biểu đồ tốc độ vẽ lại không có cột/điểm hint, hình ảnh lưu trữ Bác Hồ chỉ giữ (a)–(c), bảng GPU bỏ 0017 và lấy 1,52 giờ cho v4-clip (theo 0019), bảng hướng dẫn sử dụng, phần demo, hạn chế, hướng phát triển, bài học, kết luận và bảng phân công.

Bố cục theo template JST (A4, 2 cột cách 0,7 cm, lề T3/D2,5/T2,5/P2 cm, Times 10 pt), có trang bìa HUST/SoICT.

## Biên dịch
- **Overleaf**: New Project → Upload Project → chọn file zip của cả thư mục này. Menu → Compiler: **pdfLaTeX**, Main document: `main.tex`.
- **Máy cá nhân** (TeX Live/MacTeX): `latexmk -pdf main.tex` (hoặc chạy `pdflatex main.tex` 2 lần).
- Tiếng Việt dùng gói `vntex` (font encoding T5), có sẵn trong TeX Live đầy đủ và trên Overleaf.

## Cấu trúc
- `main.tex` – preamble, trang bìa, tiêu đề + abstract
- `sections/01..08` – các mục; `99-references.tex` – tài liệu tham khảo
- `figures/` – hình lấy từ bộ hình của nhóm; `figures/visual/` – dải ảnh (xám | model | ảnh gốc) cắt từ `phan-tich-dep-xau/`; `hust_logo.png` lấy từ file slide
- Sơ đồ kiến trúc, timeline, quy trình dữ liệu, biểu đồ theo loại dữ liệu đều vẽ bằng TikZ/pgfplots trong file .tex (sửa trực tiếp được)

## Nguồn số liệu
Mọi con số lấy từ `VN-Photo-Colorization/specs/decisions/0001–0019`, `Data/NHAT_KY_NGHIEN_CUU.md`,
báo cáo của Linh (`ket-qua-bao-cao/02_journal_paper_report_en.md`) và `phan-tich-dep-xau/` (README, selection_manifest.json, per_image_scores.csv).
Không đưa thí nghiệm degradation v2 (theo quyết định của nhóm).
