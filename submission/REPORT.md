# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603743
- **Họ và tên:** Hồ An Lộc
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall nhóm đêm mưa sẽ tăng ảo (cao hơn thực tế) vì các khung hình liền kề trong cùng một cảnh video có bối cảnh và đối tượng gần như giống hệt nhau bị chia sang cả train và val (scene leakage), khiến mô hình "nhớ" cảnh thay vì khái quát hoá. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Chất lượng mô hình sẽ bị suy giảm (có thể giảm Recall đêm mưa hoặc tăng báo động giả làm tụt F1 ban ngày) do `gen_pool` chứa nhãn ảo giác (vẽ thiếu vật, lệch hộp, vật ma) và mẫu trùng lặp/rò rỉ làm nhiễu ranh giới quyết định. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. Nhân bản cùng một mẫu nhiều lần không tạo thêm thông tin độc lập mới; cỡ mẫu hiệu dụng Kish (`ESS`) vẫn bị chặn trên bởi số lượng mẫu gốc (24) và mô hình dễ quá khớp vào 24 khung này. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn (`Targeted DR`) cho kết quả tốt hơn, vì nó thu hẹp đúng khoảng cách Sim-to-Real (lệch thang đo và tỷ lệ rớt tín hiệu thực tế) mà không phá huỷ cấu trúc đặc trưng như nhiễu quá rộng. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | `day_clear_f1` và `day_clear_recall` (cùng Precision/FPR trên `day_clear`) sẽ sụt giảm vượt ngưỡng bảo vệ `max_day_drop`, cảnh báo mô hình đang quên nhóm ban ngày quang đãng. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = **97,78 %** (`0.977778`), đêm mưa `night_rain` = **68,33 %** (`0.683333`), `macro_recall` = **89,86 %** (`0.898611`).
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = **95,45 %** (`0.954545`), độ thổi phồng `optimism_gap` = **+27,12 điểm %** (`+0.271212`).
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): Trong `honest_split`, `day_clear` chiếm đa số (360/612 mẫu) với Recall 97,78 %, kéo `overall` recall lên **91,83 %** nên che lấp điểm yếu nghiêm trọng của `night_rain` (68,33 %, 120 mẫu). Khi chia sai theo khung (`leaky_split`), toàn bộ **432/432 khung** kiểm định (`100 %`, trải trên 216 cảnh chung) bị rò rỉ từ tập huấn luyện, khiến mô hình nhớ bối cảnh thay vì học đặc trưng khái quát và thổi phồng `night_rain` Recall thêm +27,12 điểm %.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | **640** mẫu | Nguồn AI sinh điều kiện đêm mưa nhưng chứa nhiều lỗi nhãn và trùng lặp. |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | Loại **180** mẫu (60 thiếu vật + 60 lệch hộp + 60 vật ma) → còn **460** mẫu (`71,88 %`) | Precision mẫu sạch trên tập kiểm tay = **100,0 %** (`1.0`, `47/47` mẫu giữ lại đều sạch, `dirty_rejection_recall = 1.0`, `residual_noise_rate = 0.0`). |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | Loại **126** mẫu (22 rò rỉ `val` + 104 trùng lặp nội bộ) → còn **334** mẫu | Loại bỏ hoàn toàn mẫu có cosine similarity ≥ `0.95` với `real_val` và mẫu gần trùng; bước chọn theo ngân sách giữ **140** mẫu bất định cao nhất. |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | `ESS` = **215,27** | So với số lượt danh nghĩa = **852,0** (`ESS` chỉ đạt `25,27 %` số lượt danh nghĩa do trọng số `w=15` làm mẫu số `Σ w_i²` phình to). |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = **0,230357** (~`23,04 %`), khoảng cách chuẩn L2 `mean_l2_gap` = **9,851215**.
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`):
  - `real_only`: `night_rain` = **68,33 %**, `day_clear` Recall = **97,78 %** (F1 = `96,44 %`), `macro_recall` = `89,86 %`.
  - `raw_sim`: `night_rain` tụt xuống **50,00 %**, `day_clear` sập xuống **52,78 %** (F1 = `58,10 %`) vì đặc trưng Sim lệch thang đo (`mean_l2_gap = 9,85`) và thiếu rớt tín hiệu (`dropout`), kéo ranh giới quyết định lệch khỏi phân phối thật.
  - `wide_dr`: `night_rain` = **70,00 %**, `day_clear` = **98,33 %** (F1 = `96,72 %`) — nhiễu quá rộng (dropout 78 %, biên độ ±340 %) phá huỷ cấu trúc đặc trưng nên hầu như không cải thiện được `night_rain` (+1,67 điểm % so với `real_only`).
  - `targeted_dr` (sau khi sanitize loại 9 nonfinite + 4 outlier, còn 407/420 mẫu): `night_rain` vọt lên **93,33 %** (**+43,33 điểm %** so với `raw_sim`, **+25,00 điểm %** so với `real_only`), `day_clear` giữ **96,67 %** (F1 = `94,57 %`), `macro_recall` đạt **95,97 %**.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = **0,30**; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`, ngưỡng tối thiểu `0.924384`): **0,45**, **0,65**, **0,85** (lần lượt có `day_clear_f1` = `0.9218`, `0.9003`, `0.8311` đều < `0.9244`).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = **0,55** (FPR ban ngày = **5,00 %** = `0.05`, `night_rain_f1` = `0.9492`, `night_rain_recall` = `0.9333`), sai số hiệu chuẩn `ECE` = **0,039577** (`~3,96 %`).
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = **68,33 %**, F1 ban ngày = **96,44 %**.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = **43,33 %**, F1 ban ngày = **72,73 %** (sụp đổ nghiêm trọng do nhãn ảo giác và Sim chưa hiệu chỉnh).
  - `det-v2` đã lọc + Targeted DR tại `α* = 0,30` (ngưỡng 0,50 khi sweep): đêm mưa = **95,00 %**, F1 ban ngày = **94,82 %** (và tại ngưỡng hiệu chuẩn `0,55` trong `candidate_v2.json`: `night_rain` Recall = **93,33 %**, F1 = **94,92 %**; `day_clear` F1 = **95,29 %**).
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Vì tập kiểm tra này chứa ảnh tổng hợp đồng phân phối với tập huấn luyện, nên càng tăng `α` (`0,45` → `0,65`) điểm `corrupted_synth_test_recall` càng tăng (`96,50 %` → `97,20 %`) ngay cả khi mô hình đang quên nhóm `day_clear` thật (`day_clear_f1` tụt xuống `90,03 %` → `83,11 %`).
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa?
  1. `B1` (`starter/audit.py::optimism_gap`): Trả về `honest - leaky` bị ngược dấu âm, làm che giấu rò rỉ cảnh.
  2. `B2` (`starter/label_trust.py::box_area`): Không chặn âm `(x2 - x1)` và `(y2 - y1)`, khiến hộp suy biến `[-1,-1,-1,-1]` hoặc hộp giao rời nhau có `x2 < x1, y2 < y1` cho diện tích dương, làm sai `box_iou` và `filter_label_trust`.
  3. `B3` (`starter/sim_adapt.py::channel_mean_std`): Tính mean/std gộp toàn ma trận thành 1 vô hướng thay vì theo từng kênh (`axis=0`), làm hỏng bước chuẩn hoá và căn chỉnh từng chiều đặc trưng ở `Targeted DR`.
  4. `B4` (`starter/mixing.py::expected_calibration_error`): Lấy trung bình đều qua các bin thay vì có trọng số `n_b / N`, khiến 1 bin thưa chứa sai số lớn làm méo `ECE`.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn):
  1. **Dự đoán 1 (Đúng):** `leaky_split` cho `night_rain` Recall = `95,45 %` so với `honest_split` = `68,33 %`, tạo `optimism_gap = +27,12 điểm %` do 100 % khung `val` bị rò rỉ cảnh.
  2. **Dự đoán 2 (Đúng):** Trộn thẳng dữ liệu chưa lọc ở `α = 0,30` làm `night_rain` Recall tụt từ `68,33 %` xuống `43,33 %` và `day_clear_f1` sập từ `96,44 %` xuống `72,73 %`.
  3. **Dự đoán 3 (Đúng):** Oversample ×15 đạt `852` lượt danh nghĩa nhưng `ESS` chỉ đạt `215,27` (~1/4), và Recall `night_rain` chỉ lên `81,67 %` (kém xa `95,00 %` khi trộn dữ liệu tổng hợp sạch).
  4. **Dự đoán 4 (Đúng):** `targeted_dr` (`93,33 %`) vượt trội hoàn toàn `wide_dr` (`70,00 %`) và `raw_sim` (`50,00 %`) nhờ khớp đúng `dropout_p = 0,2304` và căn chỉnh mean/std theo kênh.
  5. **Dự đoán 5 (Đúng):** Khi tăng `α` lên `0,85`, `day_clear_f1` tụt từ `96,44 %` xuống `83,11 %` (`-13,33 điểm %`), vượt xa ngưỡng bảo vệ `max_day_drop = 4,0 %` và bị loại cùng `α = 0,45; 0,65`.
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`: Đưa `results/candidate_v2.json` (`selected_alpha = 0.30`, `calibrated_threshold = 0.55`) vào quy trình phát lại nhật ký (log replay) và mô phỏng vòng kín để kiểm tra độ trễ, tỷ lệ báo động giả `day_clear` theo thời gian thực và khả năng giữ ổn định dưới các cảnh đêm mưa chưa từng gặp trước khi mở cổng phát hành.
