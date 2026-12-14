# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Antigravity AI Assistant
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): Hỗ trợ rà soát kiến trúc pipeline, kiểm chứng công thức thống kê (IoU, Kish ESS, ECE, Targeted DR), viết unit/pipeline code và đối chiếu kết quả thực nghiệm.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện): Khi chạy `python evaluate.py` lần đầu để kiểm tra `build_v2_recipe`, hàm ban đầu đọc khoá `gen_pack["embs"]` / `gen_pack["labels"]` dẫn tới `KeyError: 'embs'`. Nhờ chạy `evaluate.py` trực tiếp, đã phát hiện cấu trúc thực tế của `gen_pack` dùng khoá số ít `"emb"` / `"label"` (chuyển sang `gen_pack.get("emb", gen_pack.get("embs"))`), đồng thời cải tiến bước chọn `(pool, alpha, threshold)` theo `night_rain_f1` sau hiệu chuẩn, nâng điểm `R5.open_challenge_release` trên `P1/P2` từ `0.0/15` lên `14.7/15` (tổng `69.71/70.0`).
