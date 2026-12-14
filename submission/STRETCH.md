# Phần mở rộng (Stretch) · Lab Day 27 (`t4d27`)

- **MSHV:** `2A202603743`
- **Mã nguồn:** [stretch/tune_trust.py](../stretch/tune_trust.py) (ST1) và [stretch/hard_mining.py](../stretch/hard_mining.py) (ST2)

---

## ST1 (+5 điểm) · Hiệu chỉnh ngưỡng lọc Label Trust từ tập kiểm tay

### 1. Phương pháp
Script [stretch/tune_trust.py](../stretch/tune_trust.py) quét lưới 49 cặp ngưỡng `(min_iou, min_score)` với `min_iou ∈ [0.45, 0.75]` (bước `0.05`) và `min_score ∈ [0.40, 0.70]` (bước `0.05`) trên tập kiểm tay 60 mẫu (`audit_mask`, `audit_is_clean`), chọn cấu hình thoả:
- `clean_precision_kept >= 0.98`
- Tối đa hoá số mẫu được giữ (`kept`), hoà thì ưu tiên gần cấu hình gốc `(0.60, 0.55)`.

### 2. Kết quả trên dữ liệu MSHV `2A202603743`

| Cấu hình | `min_iou` | `min_score` | `kept_trust` | `kept_curated` | `clean_precision_kept` | `dirty_rejection_recall` | `α*` | `night_rain_recall` | `day_clear_f1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mặc định | 0.60 | 0.55 | 460 | 334 | 1.0000 | 1.0000 | 0.30 | 0.9500 | 0.9508 |
| Sau hiệu chỉnh | 0.60 | 0.55 | 460 | 334 | 1.0000 | 1.0000 | 0.30 | 0.9500 | 0.9508 |

- **Nhận xét:** Trên dữ liệu MSHV `2A202603743`, cả 49 điểm trên lưới đều đạt `clean_precision_kept = 1.0000` và giữ đúng `460` mẫu sạch (`delta_kept_trust = 0`, `delta_night_rain_recall = 0.0`). Điều này cho thấy khoảng phân tách giữa mẫu sạch và mẫu lỗi nhãn ảo giác đủ rõ ràng, và ngưỡng mặc định `(0.60, 0.55)` đã nằm trong vùng tối ưu.

### 3. Lệnh chạy tái lập
```powershell
.venv\Scripts\python.exe stretch\tune_trust.py
```

---

## ST2 (+5 điểm) · Tuyển chọn mẫu khó (Hard-Example Curation) tiết kiệm ngân sách

### 1. Phương pháp
Script [stretch/hard_mining.py](../stretch/hard_mining.py) lấy toàn bộ kho dữ liệu tổng hợp đã làm sạch (`741` mẫu = `334` mẫu `gen_pool` qua lọc/khử trùng + `407` mẫu `sim_pool` qua sanitize & Targeted DR), chấm điểm độ bất định `|p - 0.5|` bằng `det-v1`, sau đó so sánh 2 chiến lược cắt giảm còn **50 % ngân sách (`370` mẫu)**:
- **Hard-mining 50 %:** giữ 370 mẫu có `|p - 0.5|` nhỏ nhất (trung bình `0.1570`).
- **Random 50 %:** chọn ngẫu nhiên 370 mẫu (`seed=42`, trung bình `|p - 0.5| = 0.2783`).

### 2. Đường cong trộn theo `α` ở cùng ngân sách

| `α` | Random `night_rain_recall` | Hard-mining `night_rain_recall` | Chênh lệch (`Hard - Rand`) | Random `day_clear_f1` | Hard-mining `day_clear_f1` |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.6833 | 0.6833 | 0.0000 | 0.9644 | 0.9644 |
| 0.15 | 0.9333 | 0.9333 | 0.0000 | 0.9646 | 0.9646 |
| 0.30 | 0.9333 | 0.9333 | 0.0000 | 0.9482 | 0.9537 |
| 0.45 | 0.9500 | 0.9500 | 0.0000 | 0.9239 | 0.9396 |
| 0.60 | 0.9667 | 0.9500 | -0.0167 | 0.9101 | 0.9189 |
| 0.75 | 0.9833 | 0.9667 | -0.0166 | 0.8852 | 0.8978 |
| 0.85 | 0.9833 | 0.9667 | -0.0166 | 0.8432 | 0.8571 |

### 3. Kết luận từ so sánh
- Với ràng buộc bảo vệ nhóm ban ngày (`max_day_drop = 0.04`, ngưỡng tối thiểu `day_clear_f1 >= 0.9244`):
  - **Random 50 %** bị loại tại `α = 0.45` (`day_clear_f1 = 0.9239 < 0.9244`), nên chỉ chọn được `α* = 0.15` với `night_rain_recall = 0.9333`.
  - **Hard-mining 50 %** giữ `day_clear_f1` cao hơn ở mọi mức `α >= 0.30` (nhờ tập trung trọng số vào các mẫu gần biên quyết định thay vì lặp lại các mẫu dễ ban ngày/ban đêm), nên vượt qua ngưỡng bảo vệ tại `α* = 0.45` và đạt `night_rain_recall = 0.9500` (`day_clear_f1 = 0.9396`).

### 4. Lệnh chạy tái lập
```powershell
.venv\Scripts\python.exe stretch\hard_mining.py
```
