# 0011 – A2-VN v2: thêm ảnh VN nhóm thu thập và trộn COCO khi fine-tune

Ngày: 2026-11-29 · Trạng thái: Kết quả đo

## Bối cảnh
A2-VN v1 (0008) giảm LPIPS trên phim chưa thấy (0,224 → 0,173) nhưng:
- quân phục vẫn chưa xanh lá (thiếu dữ liệu),
- quên COCO nặng (FID 10 → 24–29).
Đã có ảnh VN nhóm thu thập (0010): vn_train 1.830 ảnh, trong đó quân phục 429.

## Thiết lập (so với v1, đổi 2 thứ có chủ đích)
- Khởi tạo: A2 s1 (`a2_perceptual_s1/ckpt_last.pt`, G + D), như v1.
- Train mỗi fold LOFO = ViCoW 3 phim còn lại + **vn_train**; val = val fold + vn_val; G_best theo val L1.
- **Trộn COCO**: mỗi epoch rút ngẫu nhiên từ coco_train số ảnh bằng tập chính (`mix_frac 0.5`, `MixSampler`).
- lr 2e-5, batch 16, **3 + 3 epoch** (~6k ảnh/epoch ≈ 390 iteration; ≈ 2,3k iteration/fold ≈ 40 phút T4).
  v1: 20 epoch ≈ 1,6k iteration. Số lượt ảnh VN mỗi run tương đương (~19k so với ~26k).
- Config `configs/ft_vn_a2_mix.yaml`, kernel `nguynthkimchi/vnc-ftvn-a2-mix`. Ước tính ~3–3,5 giờ GPU.

Vì đổi 2 thứ (thêm dữ liệu VN + trộn COCO) nên không tách được đóng góp từng phần trên phim ViCoW.
Chấp nhận vì đây là bước phát triển model cuối (không phải ablation trục A). Nếu cần tách, chạy thêm
1 fold không trộn COCO.

## Đánh giá
- Phim bị giữ ra (sạch + xuống cấp): so với v1 cùng fold.
- **vn_test theo category** (sạch, không FID vì ít ảnh): v2 các fold, v1 các fold, A2, ảnh xám. Chính: quan_phuc.
- COCO test (sạch, có FID): mức quên so với A2 (FID 10,1) và v1 (24–29).

## Tiêu chí thành công
- ViCoW LPIPS không tệ hơn v1 quá ngưỡng nhiễu (~0,01–0,018).
- vn_test: LPIPS tốt hơn A2 và v1; quân phục ra xanh lá khi xem ảnh mẫu.
- COCO FID giảm rõ so với v1 (mục tiêu < 15).

## Kết quả (kernel `nguynthkimchi/vnc-ftvn-a2-mix`, ~0,63–0,72 giờ/fold, tổng ~3 giờ)

LPIPS ↓, model `G_best`, trung bình 4 fold (v1, v2). Output tải về `outputs/ftvn_a2mix/`.

| Tập | Ảnh xám | A2 | v1 (A2-VN) | **v2 (mix)** |
|---|---|---|---|---|
| ViCoW phim giữ ra (sạch) | ~0,173 | 0,224 | **0,168** | 0,185 |
| COCO test – FID | – | 10,1 | 24–29 | **10,2–10,4** |
| COCO test – LPIPS | – | 0,168 | 0,195–0,220 | **0,166–0,171** |
| vn_test (389 ảnh) | 0,252 | 0,196 | 0,225 | **0,182** |
| quan_phuc | 0,250 | 0,203 | 0,221 | **0,190** |
| do_vat_xua | 0,179 | 0,173 | **0,153** | 0,166 |
| trang_phuc | 0,257 | 0,207 | 0,231 | **0,202** |
| nong_thon | 0,304 | 0,181 | 0,270 | **0,150** |
| pho_kien_truc | 0,262 | 0,201 | 0,238 | **0,195** |
| con_nguoi | 0,252 | 0,196 | 0,227 | **0,191** |
| co_bieu_tuong | 0,300 | 0,237 | 0,283 | **0,191** |

CF trên vn_test (GT 47,1): A2 38,4 · v1 19,8 · **v2 41,6**. Quan_phuc (GT 47,8): A2 37,4 · v1 19,9 · v2 38,8.
Phim ViCoW, từng fold v2/v1: video1 0,197/0,192 · video2 0,196/0,177 · video3 0,180/0,154 · video4 0,169/0,147.

**Đọc kết quả**
- **Hết quên COCO**: FID về ngang A2 (10,2–10,4 so với 10,1). Trộn COCO 50% đủ.
- **Ảnh VN hiện đại**: v2 tốt nhất ở 6/7 category, rực gần đúng GT; v1 tô nhạt kiểu "tông phim" nên thua cả A2 trên ảnh hiện đại.
- **Phim ViCoW**: v2 kém v1 ~0,017 (ở mép ngưỡng nhiễu, nhất quán cả 4 phim) và hơi kém ảnh xám.
  v1 thắng nhờ tông nhạt hợp phim; v2 bị kéo về màu rực của ảnh hiện đại + COCO.
- **Quân phục vẫn CHƯA xanh lá** (xem `outputs/compare_ftvn_mix.jpg`): mũ cối, áo rằn ri ra đỏ/nâu/cam; áo quân phục ra xanh lam nhạt.
  LPIPS quân phục giảm là nhờ cảnh/da/nền, không phải nhờ đúng màu quân phục. Cờ đỏ thì v2 tô đúng hơn hẳn.
  → Thêm dữ liệu (429 ảnh quân phục train) với loss L1 + perceptual chưa đủ: đỏ và xanh lá có độ sáng L gần nhau,
  model hồi quy chọn màu "trung bình" theo ngữ cảnh COCO. Đây là lỗi **màu theo ngữ nghĩa đồ vật**.

## Kết luận
- v2 là model tốt nhất cho ảnh VN nói chung và không quên COCO → dùng làm **ứng viên chính của trục pix2pix** thay v1.
  v1 giữ làm đối chứng trên phim.
- **Cổng tuần 6 (0001) bị kích hoạt**: sau fine-tune VN vẫn sai màu đồ vật → làm pilot đưa ngữ nghĩa vào G
  (CLIP/semantic) hoặc loss phân loại màu, xem quyết định tiếp theo.
