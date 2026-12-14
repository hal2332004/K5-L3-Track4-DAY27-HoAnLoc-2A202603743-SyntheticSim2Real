"""ST1 (+5 điểm): Hiệu chỉnh ngưỡng lọc Label Trust từ tập kiểm tay 60 mẫu."""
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


def run_cp5_with_thresholds(
    pack,
    min_iou: float,
    min_score: float,
) -> dict:
    """Chạy toàn bộ pipeline lọc -> dedup -> DR -> trộn CP5 với (min_iou, min_score)."""
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    v1 = train_detector_head(X_tr, y_tr)

    keep_mask, trust_rep = label_trust.filter_label_trust(
        G, min_iou=min_iou, min_score=min_score, max_ghosts=0
    )
    audit_rep = label_trust.audit_filter_quality(
        keep_mask, G["audit_mask"], G["audit_is_clean"]
    )
    cur_mask, cur_rep = curation.dedup_and_decontaminate(
        G["emb"], keep_mask, X_va, dup_thresh=0.95, leak_thresh=0.95
    )

    sim_X, sim_y, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"])
    gap = sim_adapt.estimate_real_gap(sim_X, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(sim_X, gap, seed=0)

    synth_X = np.vstack([G["emb"][cur_mask], sim_dr])
    synth_y = np.concatenate([G["label"][cur_mask], sim_y])

    alphas = [0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.85]
    sweep_rows = []
    for a in alphas:
        mix_X, mix_y, mix_w = mixing.make_same_budget_mix(X_tr, y_tr, synth_X, synth_y, a)
        m = train_detector_head(mix_X, mix_y, sample_weight=mix_w)
        sm = audit.slice_metrics(y_va, m.predict_proba(X_va), sl_va, threshold=0.5)
        sweep_rows.append({
            "alpha": float(a),
            "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
            "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
            "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
        })

    sel = mixing.select_mix_ratio(sweep_rows, max_day_drop=0.04)
    return {
        "min_iou": float(min_iou),
        "min_score": float(min_score),
        "kept_trust": int(trust_rep["kept"]),
        "kept_curated": int(cur_rep["kept_final"]),
        "clean_precision_kept": float(audit_rep["clean_precision_kept"]),
        "dirty_rejection_recall": float(audit_rep["dirty_rejection_recall"]),
        "selected_alpha": float(sel["selected_alpha"]),
        "night_rain_recall": float(sel["selected_night_rain_recall"]),
        "day_clear_f1": float(sel["selected_day_clear_f1"]),
    }


def main() -> None:
    pack = load_pack(LAB / "data" / "my_data")
    G = pack.gen

    iou_grid = np.round(np.arange(0.45, 0.76, 0.05), 2)
    score_grid = np.round(np.arange(0.40, 0.71, 0.05), 2)

    valid_configs = []
    for iou_t in iou_grid:
        for sc_t in score_grid:
            km, rep = label_trust.filter_label_trust(
                G, min_iou=float(iou_t), min_score=float(sc_t), max_ghosts=0
            )
            aq = label_trust.audit_filter_quality(km, G["audit_mask"], G["audit_is_clean"])
            if aq["clean_precision_kept"] >= 0.98:
                valid_configs.append({
                    "min_iou": float(iou_t),
                    "min_score": float(sc_t),
                    "kept": int(rep["kept"]),
                    "clean_precision_kept": float(aq["clean_precision_kept"]),
                    "dirty_rejection_recall": float(aq["dirty_rejection_recall"]),
                })

    # Chọn cấu hình giữ lại nhiều mẫu nhất, hoà thì ưu tiên ngưỡng gần (0.60, 0.55)
    valid_configs.sort(
        key=lambda c: (-c["kept"], abs(c["min_iou"] - 0.60) + abs(c["min_score"] - 0.55))
    )
    best_cfg = valid_configs[0]

    baseline_res = run_cp5_with_thresholds(pack, min_iou=0.60, min_score=0.55)
    tuned_res = run_cp5_with_thresholds(
        pack, min_iou=best_cfg["min_iou"], min_score=best_cfg["min_score"]
    )

    out = {
        "mshv": pack.meta.get("mshv"),
        "grid_size": int(len(iou_grid) * len(score_grid)),
        "valid_configs_count": int(len(valid_configs)),
        "baseline": baseline_res,
        "tuned": tuned_res,
        "delta_kept_trust": tuned_res["kept_trust"] - baseline_res["kept_trust"],
        "delta_night_rain_recall": tuned_res["night_rain_recall"] - baseline_res["night_rain_recall"],
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
