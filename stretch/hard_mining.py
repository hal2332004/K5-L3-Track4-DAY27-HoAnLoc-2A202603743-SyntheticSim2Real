"""ST2 (+5 điểm): Tuyển chọn mẫu khó (Hard-Example Curation) tiết kiệm ngân sách."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB))

from lib.io import load_pack
from lib.model import train_detector_head
from starter import audit, curation, label_trust, mixing, sim_adapt


def sweep_curve(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    sl_va: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alphas: list[float],
) -> list[dict]:
    rows = []
    for a in alphas:
        mix_X, mix_y, mix_w = mixing.make_same_budget_mix(X_tr, y_tr, synth_X, synth_y, a)
        m = train_detector_head(mix_X, mix_y, sample_weight=mix_w)
        sm = audit.slice_metrics(y_va, m.predict_proba(X_va), sl_va, threshold=0.5)
        rows.append({
            "alpha": float(a),
            "night_rain_recall": round(float(sm["per_slice"]["night_rain"]["recall"]), 4),
            "day_clear_f1": round(float(sm["per_slice"]["day_clear"]["f1"]), 4),
            "day_clear_recall": round(float(sm["per_slice"]["day_clear"]["recall"]), 4),
        })
    return rows


def main() -> None:
    pack = load_pack(LAB / "data" / "my_data")
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    v1 = train_detector_head(X_tr, y_tr)

    # Làm sạch gen_pool + sim_pool
    keep_mask, _ = label_trust.filter_label_trust(G, min_iou=0.60, min_score=0.55, max_ghosts=0)
    cur_mask, _ = curation.dedup_and_decontaminate(G["emb"], keep_mask, X_va, dup_thresh=0.95, leak_thresh=0.95)
    sim_X, sim_y, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"])
    gap = sim_adapt.estimate_real_gap(sim_X, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(sim_X, gap, seed=0)

    clean_X = np.vstack([G["emb"][cur_mask], sim_dr])
    clean_y = np.concatenate([G["label"][cur_mask], sim_y])
    n_total = len(clean_y)
    budget_k = n_total // 2

    # 1. Hard-mining 50%: giữ 50% mẫu gần biên quyết định nhất (|p - 0.5| nhỏ nhất)
    probs = v1.predict_proba(clean_X)
    dist_to_boundary = np.abs(probs - 0.5)
    hard_idx = np.argsort(dist_to_boundary, kind="mergesort")[:budget_k]
    hard_X, hard_y = clean_X[hard_idx], clean_y[hard_idx]

    # 2. Random 50%: chọn ngẫu nhiên 50% (trung bình trên 5 seed cố định hoặc seed=42)
    rng = np.random.default_rng(42)
    rand_idx = rng.choice(n_total, size=budget_k, replace=False)
    rand_X, rand_y = clean_X[rand_idx], clean_y[rand_idx]

    alphas = [0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.85]
    hard_curve = sweep_curve(X_tr, y_tr, X_va, y_va, sl_va, hard_X, hard_y, alphas)
    rand_curve = sweep_curve(X_tr, y_tr, X_va, y_va, sl_va, rand_X, rand_y, alphas)

    hard_sel = mixing.select_mix_ratio(hard_curve, max_day_drop=0.04)
    rand_sel = mixing.select_mix_ratio(rand_curve, max_day_drop=0.04)

    out = {
        "mshv": pack.meta.get("mshv"),
        "clean_pool_size": int(n_total),
        "subset_size_50pct": int(budget_k),
        "hard_mean_abs_p_minus_05": round(float(np.mean(dist_to_boundary[hard_idx])), 4),
        "rand_mean_abs_p_minus_05": round(float(np.mean(dist_to_boundary[rand_idx])), 4),
        "hard_selected": hard_sel,
        "rand_selected": rand_sel,
        "comparison": [
            {
                "alpha": h["alpha"],
                "rand_nr_recall": r["night_rain_recall"],
                "hard_nr_recall": h["night_rain_recall"],
                "diff_nr_recall": round(h["night_rain_recall"] - r["night_rain_recall"], 4),
                "rand_dc_f1": r["day_clear_f1"],
                "hard_dc_f1": h["day_clear_f1"],
            }
            for h, r in zip(hard_curve, rand_curve)
        ],
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
