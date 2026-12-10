"""The 3 fraud profiles for ONE model: built from that model's own train slice (reference) and val slice.

Used by scripts/profiles/build_profiles.py (the first champion) and by the fraud repo's challenger training: every
registered model version carries its own profiles, so a promotion or rollback moves the profiles with the model.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from drift.profiles.profile import bin_counts_numeric, make_profile, save_profile

TIME = "trans_date_trans_time"
FEATURE_KIND = {"amt": "psi", "age": "psi", "secs_since_last": "psi", "card_avg_amt_before": "psi",
                "amt_ratio": "psi", "hour": "psi", "txn_count_24h": "psi", "category": "js", "is_first_txn": "js"}
SEASONAL = ["secs_since_last", "txn_count_24h"]


def score_edges_from(val_scores, cutoff):
    """Day 5 tail bins: val deciles + the 95/99/99.5/99.9% quantiles + the cutoff, open at both ends."""
    deciles = np.quantile(val_scores, np.linspace(0, 1, 11))
    tail = np.quantile(val_scores, [0.95, 0.99, 0.995, 0.999])
    edges = np.unique(np.concatenate([deciles, tail, [cutoff]]))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def build_fraud_profiles(reference, reference_scores, val_scores, val_y, cutoff, model_hash, meta):
    """reference: the train slice's features (+ TIME); reference_scores: the model's scores on it (same order);
    val_scores / val_y: the model's scores and labels on its val slice; cutoff: the model's alert threshold.
    meta: created, commit, ref_period, val_period, seasonal_period, seasonal_months (list of YYYY-MM)."""
    source = {"repo": "Fraud-Detection", "commit": meta["commit"]}

    # 1. Inputs vs the reference
    fraud_reference = {"service": "fraud", "baseline": "reference", "created": meta["created"],
                       "model_hash": model_hash,
                       "source": {**source, "rows": len(reference), "period": meta["ref_period"]}, "features": {}}
    for feature, kind in FEATURE_KIND.items():
        fraud_reference["features"][feature] = make_profile(reference[feature], kind)

    # 2. Scores vs val, and the val rates the precision signal needs
    edges = score_edges_from(val_scores, cutoff)
    val_alert = val_scores >= cutoff
    fraud_val_scores = {
        "service": "fraud", "baseline": "val", "created": meta["created"], "model_hash": model_hash,
        "source": {**source, "rows": len(val_scores), "period": meta["val_period"]},
        "cutoff": float(cutoff),
        "tpr": float((val_alert & (val_y == 1)).sum() / (val_y == 1).sum()),
        "fpr": float((val_alert & (val_y == 0)).sum() / (val_y == 0).sum()),
        "alert_rate": float(val_alert.mean()),
        "features": {"score": {"kind": "psi", "edges": edges, "counts": bin_counts_numeric(val_scores, edges)}},
    }

    # 3. Each reference month on its own, for the seasonal check ("<signal>@<YYYY-MM>")
    ref_month = pd.Series(reference[TIME]).dt.strftime("%Y-%m").to_numpy()
    reference_scores = np.asarray(reference_scores)
    fraud_seasonal = {"service": "fraud", "baseline": "same_month_in_reference", "created": meta["created"],
                      "model_hash": model_hash,
                      "source": {**source, "rows": len(reference), "period": meta["seasonal_period"]}, "features": {}}
    for month in meta["seasonal_months"]:
        in_month = ref_month == month
        for feature in SEASONAL:
            fraud_seasonal["features"][f"{feature}@{month}"] = make_profile(reference.loc[in_month, feature], "psi")
        fraud_seasonal["features"][f"score_psi_tail@{month}"] = {
            "kind": "psi", "edges": edges, "counts": bin_counts_numeric(reference_scores[in_month], edges)}

    return {"fraud_reference": fraud_reference, "fraud_val_scores": fraud_val_scores, "fraud_seasonal": fraud_seasonal}


def save_fraud_profiles(profiles, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, profile in profiles.items():
        save_profile(profile, out_dir / f"{name}.json")
