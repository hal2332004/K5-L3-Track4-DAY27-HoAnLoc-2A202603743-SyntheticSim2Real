"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    weighted_err = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        nb = int(np.sum(m))
        if nb > 0:
            weighted_err += (nb / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(weighted_err)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    if alpha < 0.0 or alpha > 0.95:
        raise ValueError(f"alpha must be in [0.0, 0.95], got {alpha}")
    rX = np.asarray(real_X, dtype=float)
    ry = np.asarray(real_y, dtype=int)
    sX = np.asarray(synth_X, dtype=float)
    sy = np.asarray(synth_y, dtype=int)

    B = len(ry)
    if alpha <= 0.0 or len(sy) == 0:
        return rX.copy(), ry.copy(), np.ones(B, dtype=float)

    mix_X = np.vstack([rX, sX])
    mix_y = np.concatenate([ry, sy])
    w_real = np.full(len(ry), ((1.0 - alpha) * B) / len(ry), dtype=float)
    w_synth = np.full(len(sy), (alpha * B) / len(sy), dtype=float)
    mix_w = np.concatenate([w_real, w_synth])
    return mix_X, mix_y, mix_w


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    rows_sorted = sorted(sweep_rows, key=lambda r: float(r["alpha"]))
    base = rows_sorted[0]
    base_f1 = float(base.get("day_clear_f1", base["day_clear_recall"]))
    base_rec = float(base["day_clear_recall"])
    min_allowed_f1 = base_f1 - max_day_drop
    min_allowed_rec = base_rec - max_day_drop

    eligible: list[dict] = []
    rejected_alphas: list[float] = []
    for row in rows_sorted:
        f1 = float(row.get("day_clear_f1", row["day_clear_recall"]))
        rec = float(row["day_clear_recall"])
        if (f1 + 1e-12 >= min_allowed_f1) and (rec + 1e-12 >= min_allowed_rec):
            eligible.append(row)
        else:
            rejected_alphas.append(float(row["alpha"]))

    if not eligible:
        eligible = [base]

    best = min(
        eligible,
        key=lambda r: (-round(float(r["night_rain_recall"]), 9), float(r["alpha"])),
    )
    return {
        "selected_alpha": float(best["alpha"]),
        "baseline_day_clear_f1": base_f1,
        "min_allowed_day_clear_f1": float(min_allowed_f1),
        "selected_night_rain_recall": float(best["night_rain_recall"]),
        "selected_day_clear_f1": float(best.get("day_clear_f1", best["day_clear_recall"])),
        "selected_day_clear_recall": float(best["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible],
        "rejected_alphas": rejected_alphas,
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    s_arr = np.asarray(slice_ids, dtype=int)

    thresholds = [round(0.15 + 0.05 * i, 2) for i in range(15)]
    nr_mask = s_arr == 3
    dc_mask = s_arr == 0

    candidates: list[dict] = []
    for t in thresholds:
        pred = (p_arr >= t).astype(int)
        # night_rain metrics
        if np.any(nr_mask):
            yn = y_arr[nr_mask]
            pn = pred[nr_mask]
            tp = int(np.sum((yn == 1) & (pn == 1)))
            fp = int(np.sum((yn == 0) & (pn == 1)))
            fn = int(np.sum((yn == 1) & (pn == 0)))
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            nr_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        else:
            rec = 0.0
            nr_f1 = 0.0

        # day_clear FPR
        if np.any(dc_mask):
            yd = y_arr[dc_mask]
            pd = pred[dc_mask]
            fp_d = int(np.sum((yd == 0) & (pd == 1)))
            tn_d = int(np.sum((yd == 0) & (pd == 0)))
            dc_fpr = fp_d / (fp_d + tn_d) if (fp_d + tn_d) > 0 else 0.0
        else:
            dc_fpr = 0.0

        candidates.append({
            "threshold": float(t),
            "night_rain_f1": float(nr_f1),
            "night_rain_recall": float(rec),
            "day_clear_fpr": float(dc_fpr),
        })

    feasible = [c for c in candidates if c["day_clear_fpr"] <= max_day_fpr + 1e-12]
    if feasible:
        best = min(
            feasible,
            key=lambda c: (-round(c["night_rain_f1"], 9), abs(c["threshold"] - 0.50)),
        )
    else:
        best = min(
            candidates,
            key=lambda c: (c["day_clear_fpr"], -round(c["night_rain_f1"], 9), abs(c["threshold"] - 0.50)),
        )
    return best


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    from lib.model import train_detector_head
    from starter.audit import slice_metrics
    from starter.label_trust import filter_label_trust, audit_filter_quality
    from starter.curation import dedup_and_decontaminate, select_informative_budget
    from starter.sim_adapt import sanitize_sim_pool, estimate_real_gap, apply_targeted_dr

    v1 = train_detector_head(real_train_X, real_train_y)

    # 1. Adaptive Label Trust on gen_pack (use audit subset if available)
    best_iou, best_score = 0.60, 0.55
    if "audit_mask" in gen_pack and "audit_is_clean" in gen_pack:
        audit_mask = np.asarray(gen_pack["audit_mask"], dtype=bool)
        audit_clean = np.asarray(gen_pack["audit_is_clean"], dtype=int)
        best_kept = -1
        for iou_t in (0.50, 0.55, 0.60, 0.65, 0.70):
            for sc_t in (0.45, 0.50, 0.55, 0.60, 0.65):
                km, rep = filter_label_trust(gen_pack, min_iou=iou_t, min_score=sc_t, max_ghosts=0)
                aq = audit_filter_quality(km, audit_mask, audit_clean)
                if aq["clean_precision_kept"] >= 0.98 and rep["kept"] > best_kept:
                    best_kept = rep["kept"]
                    best_iou, best_score = iou_t, sc_t

    trust_mask, _ = filter_label_trust(gen_pack, min_iou=best_iou, min_score=best_score, max_ghosts=0)
    gen_embs = np.asarray(gen_pack.get("emb", gen_pack.get("embs")), dtype=float)
    gen_labels = np.asarray(gen_pack.get("label", gen_pack.get("labels")), dtype=int)
    finite_gen = np.all(np.isfinite(gen_embs), axis=1)
    trust_mask = trust_mask & finite_gen

    curated_mask, _ = dedup_and_decontaminate(gen_embs, trust_mask, real_val_X, dup_thresh=0.95, leak_thresh=0.95)
    gen_probs = v1.predict_proba(gen_embs)
    if int(np.sum(curated_mask)) > 160:
        curated_mask = select_informative_budget(gen_labels, gen_probs, curated_mask, budget_k=160, min_class_ratio=0.40)

    gen_X_clean = gen_embs[curated_mask]
    gen_y_clean = gen_labels[curated_mask]

    # 2. Sanitize & Targeted DR on sim_pool
    sim_X_clean, sim_y_clean, _ = sanitize_sim_pool(sim_embs, sim_labels, max_abs=20.0)
    if len(sim_X_clean) > 0 and len(real_unlabeled_nr) > 0:
        gap = estimate_real_gap(sim_X_clean, real_unlabeled_nr)
        sim_dr = apply_targeted_dr(sim_X_clean, gap, seed=0, jitter_range=0.15)
        sim_keep, _ = dedup_and_decontaminate(
            sim_dr, np.ones(len(sim_dr), dtype=bool), real_val_X, dup_thresh=0.98, leak_thresh=0.95
        )
        sim_X_clean = sim_dr[sim_keep]
        sim_y_clean = sim_y_clean[sim_keep]

    # 3. Evaluate candidate synthetic pools (gen+sim, sim_only, gen_only) across alphas & calibrated thresholds
    pools: list[tuple[np.ndarray, np.ndarray]] = []
    if len(gen_X_clean) > 0 and len(sim_X_clean) > 0:
        pools.append((np.vstack([gen_X_clean, sim_X_clean]), np.concatenate([gen_y_clean, sim_y_clean])))
    if len(sim_X_clean) > 0:
        pools.append((sim_X_clean, sim_y_clean))
    if len(gen_X_clean) > 0:
        pools.append((gen_X_clean, gen_y_clean))

    base_probs = v1.predict_proba(real_val_X)
    base_sm = slice_metrics(real_val_y, base_probs, real_val_slices, threshold=0.5)
    base_dc_f1 = base_sm["per_slice"]["day_clear"]["f1"]
    base_dc_rec = base_sm["per_slice"]["day_clear"]["recall"]
    base_cal = calibrate_decision_threshold(real_val_y, base_probs, real_val_slices, max_day_fpr=0.05)

    best_score = base_cal["night_rain_f1"]
    best_model = v1
    best_th = float(base_cal["threshold"])

    if pools:
        alphas = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
        for synth_X, synth_y in pools:
            for a in alphas:
                mix_X, mix_y, mix_w = make_same_budget_mix(real_train_X, real_train_y, synth_X, synth_y, a)
                m = train_detector_head(mix_X, mix_y, sample_weight=mix_w)
                val_p = m.predict_proba(real_val_X)
                cal = calibrate_decision_threshold(real_val_y, val_p, real_val_slices, max_day_fpr=0.05)
                sm = slice_metrics(real_val_y, val_p, real_val_slices, threshold=cal["threshold"])
                dc_f1 = sm["per_slice"]["day_clear"]["f1"]
                dc_rec = sm["per_slice"]["day_clear"]["recall"]
                ece = expected_calibration_error(real_val_y, val_p)
                if (
                    dc_f1 + 1e-12 >= base_dc_f1 - 0.035
                    and dc_rec + 1e-12 >= base_dc_rec - 0.035
                    and ece <= 0.12
                ):
                    score = cal["night_rain_f1"] - 0.1 * max(0.0, ece - 0.05)
                    if score > best_score + 1e-9:
                        best_score = score
                        best_model = m
                        best_th = float(cal["threshold"])

    return {
        "w": best_model.w.copy(),
        "b": float(best_model.b),
        "threshold": best_th,
    }
