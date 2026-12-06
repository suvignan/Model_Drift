import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, roc_auc_score

from drift.metrics.psi import *  # moved to src/drift on Day 10
from drift.metrics.distances import *  # moved to src/drift on Day 10
from drift.metrics.nulls import *  # moved to src/drift on Day 10
from drift.metrics.thresholds import *  # moved to src/drift on Day 10
from drift.metrics.performance import *  # moved to src/drift on Day 10
from drift.profiles.profile import *  # moved to src/drift on Day 10
from drift.spec.loader import *  # moved to src/drift on Day 10

# Which score each feature uses (Day 3, subtask 7)
FEATURE_KIND = {
    "amt": "psi",
    "age": "psi",
    "secs_since_last": "psi",
    "card_avg_amt_before": "psi",
    "amt_ratio": "psi",
    "hour": "psi",
    "txn_count_24h": "psi",
    "category": "js",
    "is_first_txn": "js",
}


# ---------- Day 6: inject drift and run every detector ----------

def weighted_sample(df, weights, n=70_000, seed=42):
    """n rows drawn WITH replacement, row i with probability weights[i] / sum(weights)."""
    rng = np.random.default_rng(seed)
    p = np.asarray(weights, dtype=float)
    p = p / p.sum()
    idx = rng.choice(len(df), size=n, replace=True, p=p)
    return df.iloc[idx].reset_index(drop=True)


def make_context(reference, val, thresholds, top_features, score_fn, thresh):
    """Everything run_detectors needs, prepared ONCE (rulers, baselines, model).

    reference    : the train split (input-drift baseline)
    val          : the val split (score and performance baseline)
    thresholds   : the loaded config/thresholds_fraud.json
    top_features : the top-3 features by gain
    score_fn     : function(df) -> fraud scores, through the fraud repo's own pipeline
    thresh       : the alert cutoff (0.90)
    """
    ctx = {"thresholds": thresholds["features"], "top_features": top_features,
           "score_fn": score_fn, "thresh": thresh}

    # input rulers: one profile per feature, built on the reference (Day 4)
    ctx["profiles"] = {}
    for feature, kind in FEATURE_KIND.items():
        ctx["profiles"][feature] = make_profile(reference[feature], kind)

    # score ruler: val deciles + tail quantiles + the cutoff (Day 5)
    val_scores = score_fn(val)
    deciles = np.quantile(val_scores, np.linspace(0, 1, 11))
    tail = np.quantile(val_scores, [0.95, 0.99, 0.995, 0.999])
    edges = np.unique(np.concatenate([deciles, tail, [thresh]]))
    edges[0], edges[-1] = -np.inf, np.inf
    ctx["score_edges"] = edges
    ctx["val_score_counts"] = bin_counts_numeric(val_scores, edges)
    ctx["val_score_ids"] = bucket_ids(val_scores, {"kind": "psi", "edges": edges, "counts": ctx["val_score_counts"]})
    ctx["score_q99"] = {}            # filled on demand, one luck level per window size

    # val's behaviour at the cutoff (for the prior-drift check) and its recall range
    y = val["is_fraud"].values
    alert = val_scores >= thresh
    ctx["val_alert_rate"] = alert.mean()
    ctx["val_TPR"] = (alert & (y == 1)).sum() / (y == 1).sum()
    ctx["val_FPR"] = (alert & (y == 0)).sum() / (y == 0).sum()
    recall_at = lambda yy, ss: recall_score(yy, ss >= thresh)
    _, lo, hi = boot_ci(y, val_scores, recall_at, n_boot=200, seed=42)
    ctx["val_recall_lo"] = lo
    ctx["val_recall_hi"] = hi
    return ctx


def score_null_q99(ctx, n, n_draws=200, seed=42):
    """Luck level of the score PSI for a window of n rows: random val rows vs the rest (Day 5). Cached per n."""
    if n in ctx["score_q99"]:
        return ctx["score_q99"][n]
    full = ctx["val_score_counts"]
    ids = ctx["val_score_ids"]
    rng = np.random.default_rng(seed)
    nulls = []
    for _ in range(n_draws):
        # n can be larger than val (e.g. 300k): then the fake window is drawn with replacement
        idx = rng.choice(len(ids), size=n, replace=n > len(ids))
        sample = np.bincount(ids[idx], minlength=len(full))
        rest = full - sample if n <= len(ids) else full
        nulls.append(score_from_counts(rest, sample, "psi"))
    ctx["score_q99"][n] = float(np.quantile(nulls, 0.99))
    return ctx["score_q99"][n]


def run_detectors(win, name, ctx):
    """All signals for one window, measured the same way every time."""
    thresh = ctx["thresh"]
    out = {"scenario": name, "n": len(win), "frauds": int(win["is_fraud"].sum()),
           "fraud_rate_%": win["is_fraud"].mean() * 100}

    # 1. INPUT: each feature's score vs the reference, its level, and the window level (Day 4)
    input_scores = {}
    input_levels = {}
    best_feature = None
    best_ratio = -1.0
    for feature, kind in FEATURE_KIND.items():
        profile = ctx["profiles"][feature]
        score = score_from_counts(profile["counts"], window_counts(win[feature], profile), kind)
        t = ctx["thresholds"][feature]
        input_scores[feature] = float(score)
        input_levels[feature] = feature_level(score, t["amber"], t["red"])
        if t["alert"] and score / t["amber"] > best_ratio:
            best_ratio = score / t["amber"]
            best_feature = feature
    alerting = {}
    for feature in input_levels:
        if ctx["thresholds"][feature]["alert"]:
            alerting[feature] = input_levels[feature]
    out["input_scores"] = input_scores
    out["input_levels"] = input_levels
    out["window_level"] = window_level(alerting, ctx["top_features"])
    out["top_feature"] = best_feature
    out["top_ratio"] = best_ratio            # score / amber of the top feature

    # 2. SCORE: rescore with the fraud repo pipeline; score PSI vs val and its level; alert rate (Day 5)
    scores = ctx["score_fn"](win)
    win_counts = bin_counts_numeric(scores, ctx["score_edges"])
    score_psi = score_from_counts(ctx["val_score_counts"], win_counts, "psi")
    q99 = score_null_q99(ctx, len(win))
    out["score_psi"] = float(score_psi)
    out["score_q99"] = q99
    out["score_level"] = feature_level(score_psi, q99, 2 * q99)
    alert_rate = (scores >= thresh).mean()
    out["alert_rate_%"] = alert_rate * 100
    out["alert_rate_change_%"] = (alert_rate - ctx["val_alert_rate"]) / ctx["val_alert_rate"] * 100

    # 3. PERFORMANCE (needs labels): recall and precision with ranges, the prior-drift check, ROC-AUC (Day 5)
    y = win["is_fraud"].values
    recall_at = lambda yy, ss: recall_score(yy, ss >= thresh)
    prec_at = lambda yy, ss: precision_score(yy, ss >= thresh, zero_division=0)
    out["recall"], out["recall_lo"], out["recall_hi"] = boot_ci(y, scores, recall_at, n_boot=200, seed=42)
    out["precision"], out["precision_lo"], out["precision_hi"] = boot_ci(y, scores, prec_at, n_boot=200, seed=42)
    out["recall_overlaps_val"] = bool((out["recall_lo"] <= ctx["val_recall_hi"]) and (out["recall_hi"] >= ctx["val_recall_lo"]))
    pi = y.mean()
    TPR = ctx["val_TPR"]
    FPR = ctx["val_FPR"]
    out["expected_precision"] = pi * TPR / (pi * TPR + (1 - pi) * FPR)
    out["roc_auc"] = roc_auc_score(y, scores)
    return out
