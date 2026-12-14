# Kế hoạch thực hiện Lab Day 27 (`t4d27`) — Cơ bản & Điểm Bonus

> **Mục tiêu:** Hoàn thành toàn bộ phần **Core (70đ máy chấm D + 30đ giảng viên chấm J)**, thử thách mở **`build_v2_recipe` (15đ)** và phần **Bonus / Stretch (+10đ)** để đạt tổng điểm tối đa `min(100, core + bonus)`.

---

## 1. Nguyên tắc & Quy định bắt buộc

- **Các tệp được phép sửa:**
  - `MSHV.txt`
  - `starter/audit.py`, `starter/label_trust.py`, `starter/curation.py`, `starter/sim_adapt.py`, `starter/mixing.py`
  - `submission/REPORT.md`, `submission/REFLECTION.md`
  - Phần mở rộng (bonus): `stretch/tune_trust.py`, `stretch/hard_mining.py`, `submission/STRETCH.md`
  - Tài liệu kế hoạch cá nhân: `plan.md`
- **Tuyệt đối KHÔNG sửa các tệp trong `FROZEN.sha256`:** `lib/*`, `data/generate.py`, `run.py`, `evaluate.py`, `tests/*`, `pyproject.toml`, `uv.lock`, `requirements.lock`, `Makefile`, `REPORT_TEMPLATE.md`, `REFLECTION_TEMPLATE.md`.
- **Không chỉnh sửa thủ công** các tệp JSON/PNG trong `results/` — toàn bộ phải được sinh từ `python run.py all`.

---

## 2. Giai đoạn 0 — Thiết lập môi trường & CP0 (15 phút)

- [ ] Tạo/kích hoạt môi trường ảo Python (3.11–3.13) và cài đặt gói theo `requirements.lock` / `uv.lock`:
  ```powershell
  uv sync --locked
  # hoặc:
  python -m venv .venv
  .venv\Scripts\Activate.ps1
  python -m pip install --require-hashes -r requirements.lock
  ```
- [ ] Ghi mã số học viên vào `MSHV.txt` (ví dụ `2A202603743`, chỉ 1 dòng, không dấu ngoặc kép).
- [ ] Sinh dữ liệu cá nhân và khởi tạo báo cáo:
  ```powershell
  python run.py gen-data
  python run.py init-report
  python run.py preflight
  ```
- [ ] Điền **5 dự đoán ban đầu** vào Mục 1 của `submission/REPORT.md` trước khi chạy các thí nghiệm.
- [ ] Kiểm tra mốc CP0:
  ```powershell
  python run.py check CP0
  ```

---

## 3. Giai đoạn 1 — Phần Cơ bản (Core: CP1 → CP5 + `build_v2_recipe`)

### 3.1. CP1 — Kiểm toán theo lát cắt & chống rò rỉ cảnh (`starter/audit.py`) · 7đ + 2đ (`B1`)
- [ ] **Sửa bug `B1` (`optimism_gap`):** Đảm bảo dấu của `leaky_recall - honest_recall` dương khi bản chia sai thổi phồng điểm.
- [ ] **`slice_metrics`:** Tính chỉ số theo từng lát cắt (`day_clear`, `night_rain`, ...); xử lý an toàn lát cắt rỗng (`count == 0`) để không chia cho 0 và không tính vào mẫu số `macro_recall`.
- [ ] **`check_scene_leakage`:** Phát hiện `scene_id` xuất hiện đồng thời ở cả `train` và `val`.
- [ ] **`group_scene_split`:** Chia tập theo nhóm `scene_id` nguyên vẹn, đảm bảo tập `train` không rỗng khi có > 1 cảnh.
- [ ] Kiểm tra: `python run.py check CP1` → `ĐẠT`.

### 3.2. CP2 — Cổng kiểm chứng độ tin cậy nhãn (`starter/label_trust.py`) · 8đ + 2đ (`B2`)
- [ ] **Sửa bug `B2` (`box_area`):** Xử lý hộp không hợp lệ (`x2 < x1` hoặc `y2 < y1`) trả về diện tích `0.0` (clamp `max(0, x2 - x1) * max(0, y2 - y1)`), tránh trả về số dương khi hai chiều đều âm.
- [ ] **`box_iou`:** Tính IoU chuẩn xác giữa hai hộp giới hạn, xử lý mẫu số bằng 0.
- [ ] **`filter_label_trust`:** Lọc mẫu AI sinh theo ngưỡng `min_iou` và `min_score`, phân loại lý do loại bỏ đúng thứ tự ưu tiên để `kept + rejected == total` (xử lý mẫu vừa lệch hộp vừa có vật ma *ghost*).
- [ ] **`audit_filter_quality`:** Đánh giá `clean_precision_kept` và tỷ lệ giữ lại trên tập kiểm tay 60 mẫu.
- [ ] Kiểm tra: `python run.py check CP2` → `ĐẠT`.

### 3.3. CP3 — Khử rò rỉ, khử trùng lặp, ESS & chọn mẫu theo ngân sách (`starter/curation.py`) · 10đ
- [ ] **`cosine_sim_matrix`:** Tính ma trận độ tương đồng cosine chuẩn hoá L2 (tránh chia cho 0 với vector 0).
- [ ] **`dedup_and_decontaminate`:**
  1. Khử rò rỉ với `val_embs` trước (`cosine_sim >= threshold`).
  2. Khử trùng lặp nội bộ bằng cách so sánh từng ứng viên với các mẫu **đã được giữ** trước đó.
- [ ] **`effective_sample_size`:** Tính cỡ mẫu hiệu dụng Kish: `ESS = (Σ w_i)² / Σ (w_i²)`.
- [ ] **`select_informative_budget`:** Bảo đảm hạn mức tối thiểu `min_class_ratio` cho từng lớp trước, phần ngân sách còn lại ưu tiên mẫu có độ bất định cao nhất (`|p - 0.5|` nhỏ nhất).
- [ ] Kiểm tra: `python run.py check CP3` → `ĐẠT`.

### 3.4. CP4 — Làm sạch Sim, đo Gap & Targeted DR (`starter/sim_adapt.py`) · 12đ + 2đ (`B3`)
- [ ] **Sửa bug `B3` (`channel_mean_std`):** Tính mean và std riêng cho từng chiều đặc trưng (`axis=0`), không gộp thành 1 vô hướng.
- [ ] **`sanitize_sim_pool`:** Kiểm tra `np.isfinite` trước khi so sánh `|x| > max_abs` để tách bạch lỗi `NaN/Inf` và nhóm outlier.
- [ ] **`estimate_real_gap`:** Tách riêng các phần tử mất tín hiệu (`|x| <= zero_tol`) khi ước lượng mean/std của dữ liệu thật, tránh thu hẹp phương sai hai lần.
- [ ] **`apply_targeted_dr`:** Căn chỉnh thang đo đặc trưng Sim theo phân phối Real và áp dụng mô phỏng mất tín hiệu (dropout) + nhiễu có mục tiêu. Mục tiêu: tăng Recall `night_rain` ≥ **+25 điểm %** so với `raw_sim` (và đạt ≥ **68 %** trên `H1–H5`).
- [ ] Kiểm tra: `python run.py check CP4` → `ĐẠT`.

### 3.5. CP5 — Trộn cùng ngân sách, bảo vệ F1, hiệu chuẩn & Thử thách mở (`starter/mixing.py`) · 25đ + 2đ (`B4`)
- [ ] **Sửa bug `B4` (`expected_calibration_error`):** Tính `ECE` bằng trung bình **có trọng số** theo tỷ lệ mẫu mỗi bin (`n_b / N`), không lấy trung bình đều.
- [ ] **`make_same_budget_mix`:** Trộn dữ liệu thật và tổng hợp trong cùng ngân sách huấn luyện cố định.
- [ ] **`select_mix_ratio`:** Chọn `α*` tối ưu cho `night_rain` mà **cả** `day_clear_f1` **lẫn** `day_clear_recall` không sụt quá `max_day_drop` so với `α = 0`.
- [ ] **`calibrate_decision_threshold`:** Quét lưới 15 mốc `[0.15, 0.20, ..., 0.85]`, chọn ngưỡng thoả ràng buộc `max_day_fpr` (và xử lý fallback khi không mốc nào đạt).
- [ ] **Thử thách mở `build_v2_recipe` (15đ trên `E1–E5`):**
  - Tự động kết hợp làm sạch `gen_pool` + `sim_pool`, cân bằng lớp, chọn tỷ lệ trộn và hiệu chuẩn ngưỡng dựa trên thống kê đầu vào thực tế.
  - Không hard-code tham số theo dữ liệu `MSHV` cá nhân; kiểm tra trên cả `P1`, `P2` (và `E1–E5` khi có Release Pack).
- [ ] Kiểm tra:
  ```powershell
  python run.py check CP5
  python evaluate.py
  ```

---

## 4. Giai đoạn 2 — Phần Điểm Bonus / Stretch (+10 điểm)

> Chi tiết yêu cầu xem tại [docs/STRETCH.md](docs/STRETCH.md). Mã nguồn đặt trong `stretch/` và báo cáo đặt trong `submission/STRETCH.md`.

### 4.1. ST1 (+5 điểm) — Hiệu chỉnh ngưỡng lọc Label Trust từ tập kiểm tay
- [ ] Tạo `stretch/tune_trust.py`:
  - Quét lưới cặp ngưỡng `(min_iou, min_score)` trên tập con 60 mẫu kiểm tay (`audit_mask`, `audit_is_clean`).
  - Chọn cấu hình thoả `clean_precision_kept >= 0.98` và tối đa hoá số mẫu giữ lại.
  - Chạy lại bước trộn ở CP5 với bộ ngưỡng tối ưu để đo mức thay đổi Recall `night_rain` so với ngưỡng mặc định `(0.60, 0.55)`.

### 4.2. ST2 (+5 điểm) — Tuyển chọn mẫu khó (Hard-Example Curation)
- [ ] Tạo `stretch/hard_mining.py`:
  - Dùng `det-v1` chấm điểm độ bất định trên kho dữ liệu tổng hợp đã làm sạch.
  - Chỉ giữ lại **50 % mẫu gần biên quyết định nhất** (`|p - 0.5|` nhỏ nhất).
  - So sánh đường cong trộn theo `α` giữa **chọn ngẫu nhiên 50 %** và **hard-mining 50 %** ở cùng ngân sách huấn luyện.

### 4.3. Tài liệu hoá phần Bonus
- [ ] Tạo `submission/STRETCH.md` trình bày:
  - Phương pháp thực hiện `ST1` và `ST2`.
  - Bảng số liệu đối chiếu trước/sau khi tinh chỉnh ngưỡng (`ST1`) và so sánh đường cong `α` giữa random 50 % vs hard-mining 50 % (`ST2`).
  - Lệnh chạy tái lập kết quả cho cả hai script trong `stretch/`.

---

## 5. Giai đoạn 3 — Tài liệu hoá (CP6), Kiểm tra toàn diện & Commit

- [ ] Chạy toàn bộ pipeline và bộ đánh giá:
  ```powershell
  python run.py all
  python evaluate.py
  python run.py submit-check
  ```
- [ ] Hoàn thiện `submission/REPORT.md` (30đ J1–J4):
  - **J1:** Đối chiếu 5 dự đoán ban đầu với số đo thực tế từ `results/`.
  - **J2:** Phân tích rò rỉ cảnh (`honest` vs `leaky`), phễu lọc dữ liệu sinh và trần `ESS`.
  - **J3:** So sánh 4 cấu hình Sim2Real/DR ở CP4, giải thích lỗi của `raw_sim` và tác hại của `wide_dr`.
  - **J4:** Biện luận chọn `α*`, vai trò ràng buộc nhóm bảo vệ `day_clear`, bẫy tập test sinh và đề xuất kiểm định vòng kín cho Buổi 13.
- [ ] Hoàn thiện `submission/REFLECTION.md` (J5): khai báo trung thực công cụ AI đã dùng và nêu cụ thể phép kiểm chứng độc lập.
- [ ] Kiểm tra lại không còn chuỗi `_(điền)_` trong `submission/REPORT.md` và `submission/REFLECTION.md`.
- [ ] Đảm bảo `python run.py submit-check` in **`SẴN SÀNG NỘP`**.
- [ ] Commit và push lên repo **Public** cá nhân, sau đó lấy SHA-40 ký tự (`git rev-parse HEAD`) để nộp LMS:
  ```powershell
  git add -- MSHV.txt starter/ results/ submission/ stretch/ plan.md
  git status
  git commit -m "CP6: complete t4d27 lab, bonus stretch and report"
  git push -u origin HEAD
  git rev-parse HEAD
  ```
