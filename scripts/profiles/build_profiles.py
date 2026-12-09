"""Build the reference profiles the drift job reads (profiles/*.json), and prove they score exactly like the raw data.

    python scripts/profiles/build_profiles.py
"""
import hashlib
import json
import subprocess
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from drift.adapters.recsys import top_articles, week_profile
from drift.metrics.distances import js_drift
from drift.metrics.psi import psi, score_from_counts
from drift.profiles.profile import (bin_counts_categorical, bin_counts_numeric, load_profile, make_profile,
                                    save_profile, window_counts)

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data/processed"
OUT = ROOT / "profiles"
TODAY = date.today().isoformat()
TOL = 1e-12

# The model each profile was built for, in the form the service reports it (Day 12 preflight: the job compares it
# with the running service before computing anything; a mismatch = red "profile built for another model").
FRAUD_REPO = ROOT.parent / "Fraud Detection"
TICKETS_REPO = ROOT.parent / "Support Ticket Routing"
RECSYS_REPO = ROOT.parent / "Recommendation System"
FRAUD_HASH = hashlib.md5((FRAUD_REPO / "models/model.json").read_bytes()).hexdigest()[:12]         # /health model_version
TICKETS_HASH = json.loads((TICKETS_REPO / "models/manifest.json").read_text())["checksums"][
    "models/logreg_b.joblib"][:12]                                                                # /version model_sha256
SERVED = json.loads((RECSYS_REPO / "artifacts/recommendation_table/serving/serving_manifest.json").read_text())

FEATURE_KIND = {"amt": "psi", "age": "psi", "secs_since_last": "psi", "card_avg_amt_before": "psi",
                "amt_ratio": "psi", "hour": "psi", "txn_count_24h": "psi", "category": "js", "is_first_txn": "js"}


def commit_of(repo):
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def worst_gap(pairs):
    """Largest |profile score - raw score| over a list of (profile, raw) pairs."""
    gaps = [abs(a - b) for a, b in pairs]
    return max(gaps)


# ---------- fraud: inputs vs the reference ----------
reference = pd.read_parquet(PROC / "fraud/reference.parquet")
val = pd.read_parquet(PROC / "fraud/val.parquet")
current = pd.read_parquet(PROC / "fraud/current.parquet")
windows = {"val": val}
for m in sorted(current["month"].unique()):
    windows[m] = current[current["month"] == m]

fraud_reference = {
    "service": "fraud", "baseline": "reference", "created": TODAY, "model_hash": FRAUD_HASH,
    "source": {"repo": "Fraud-Detection", "commit": commit_of(ROOT.parent / "Fraud Detection"),
               "rows": len(reference), "period": "2019-01-01..2020-03-20"},
    "features": {},
}
for feature, kind in FEATURE_KIND.items():
    fraud_reference["features"][feature] = make_profile(reference[feature], kind)
save_profile(fraud_reference, OUT / "fraud_reference.json")

loaded = load_profile(OUT / "fraud_reference.json")
pairs = []
for name, window in windows.items():
    for feature, kind in FEATURE_KIND.items():
        p = loaded["features"][feature]
        from_profile = score_from_counts(p["counts"], window_counts(window[feature], p), kind)
        if kind == "psi":
            raw, _ = psi(reference[feature], window[feature])
        else:
            raw = js_drift(reference[feature], window[feature])
        pairs.append((from_profile, raw))
gap = worst_gap(pairs)
print(f"fraud_reference: {len(pairs)} scores (9 features x {len(windows)} windows), max |profile - raw| = {gap:.1e}")
assert gap <= TOL


# ---------- fraud: scores vs val (Day 5 tail bins) ----------
CUTOFF = 0.90
scores_val = pd.read_parquet(PROC / "fraud/scores_val.parquet")
scores_cur = pd.read_parquet(PROC / "fraud/scores_current.parquet")
val_scores = scores_val["score"].values
val_y = scores_val["is_fraud"].values

deciles = np.quantile(val_scores, np.linspace(0, 1, 11))
tail = np.quantile(val_scores, [0.95, 0.99, 0.995, 0.999])
score_edges = np.unique(np.concatenate([deciles, tail, [CUTOFF]]))
score_edges[0], score_edges[-1] = -np.inf, np.inf

val_alert = val_scores >= CUTOFF
fraud_val_scores = {
    "service": "fraud", "baseline": "val", "created": TODAY, "model_hash": FRAUD_HASH,
    "source": {"repo": "Fraud-Detection", "commit": commit_of(ROOT.parent / "Fraud Detection"),
               "rows": len(scores_val), "period": "2020-03-21..2020-06-21"},
    "cutoff": CUTOFF,
    "tpr": float((val_alert & (val_y == 1)).sum() / (val_y == 1).sum()),
    "fpr": float((val_alert & (val_y == 0)).sum() / (val_y == 0).sum()),
    "alert_rate": float(val_alert.mean()),
    "features": {"score": {"kind": "psi", "edges": score_edges, "counts": bin_counts_numeric(val_scores, score_edges)}},
}
save_profile(fraud_val_scores, OUT / "fraud_val_scores.json")

loaded = load_profile(OUT / "fraud_val_scores.json")
p = loaded["features"]["score"]
cur_month = scores_cur["trans_date_trans_time"].dt.strftime("%Y-%m")
pairs = []
for m in sorted(cur_month.unique()):
    window_scores = scores_cur.loc[cur_month == m, "score"].values
    from_profile = score_from_counts(p["counts"], bin_counts_numeric(window_scores, p["edges"]), "psi")
    raw = score_from_counts(bin_counts_numeric(val_scores, score_edges),
                            bin_counts_numeric(window_scores, score_edges), "psi")
    pairs.append((from_profile, raw))
gap = worst_gap(pairs)
print(f"fraud_val_scores: {len(pairs)} months, {len(p['counts']) - 1} bins, max |profile - raw| = {gap:.1e}")
assert gap <= TOL


# ---------- fraud: each reference month on its own, for the seasonal check ----------
# Keys "<signal>@<YYYY-MM>". Inputs use that month's own quantile edges (as psi(last_year, now) does);
# the score uses the val tail-bin edges (as score_psi_tail does).
scores_ref = pd.read_parquet(PROC / "fraud/scores_reference.parquet")
ref_month = reference["trans_date_trans_time"].dt.strftime("%Y-%m")
score_ref_month = scores_ref["trans_date_trans_time"].dt.strftime("%Y-%m")
SEASONAL = ["secs_since_last", "txn_count_24h"]

fraud_seasonal = {
    "service": "fraud", "baseline": "same_month_in_reference", "created": TODAY, "model_hash": FRAUD_HASH,
    "source": {"repo": "Fraud-Detection", "commit": commit_of(ROOT.parent / "Fraud Detection"),
               "rows": len(reference), "period": "2019-01..2019-12"},
    "features": {},
}
for month in [f"2019-{k:02d}" for k in range(1, 13)]:
    for feature in SEASONAL:
        fraud_seasonal["features"][f"{feature}@{month}"] = make_profile(reference.loc[ref_month == month, feature], "psi")
    month_scores = scores_ref.loc[score_ref_month == month, "score"].values
    fraud_seasonal["features"][f"score_psi_tail@{month}"] = {
        "kind": "psi", "edges": score_edges, "counts": bin_counts_numeric(month_scores, score_edges)}
save_profile(fraud_seasonal, OUT / "fraud_seasonal.json")

loaded = load_profile(OUT / "fraud_seasonal.json")
pairs = []
for m in sorted(current["month"].unique()):
    last = m.replace("2020", "2019")
    for feature in SEASONAL:
        p = loaded["features"][f"{feature}@{last}"]
        pairs.append((score_from_counts(p["counts"], window_counts(windows[m][feature], p), "psi"),
                      psi(reference.loc[ref_month == last, feature], windows[m][feature])[0]))
    p = loaded["features"][f"score_psi_tail@{last}"]
    window_scores = scores_cur.loc[cur_month == m, "score"].values
    pairs.append((score_from_counts(p["counts"], bin_counts_numeric(window_scores, p["edges"]), "psi"),
                  score_from_counts(bin_counts_numeric(scores_ref.loc[score_ref_month == last, "score"].values, score_edges),
                                    bin_counts_numeric(window_scores, score_edges), "psi")))
gap = worst_gap(pairs)
print(f"fraud_seasonal: {len(pairs)} values (3 signals x 7 months), max |profile - raw| = {gap:.1e}")
assert gap <= TOL


# ---------- tickets: train (the monitor-only "how far from training" line) ----------
preds = pd.read_parquet(PROC / "tickets/router_preds_day9.parquet")
TICKET_MONTHS = sorted(preds["month"].unique())
LIVE_MONTHS = [m for m in TICKET_MONTHS if m >= "2025-01"]
# The rolling 2-month reference is NOT a file: the tickets adapter rebuilds it from the log for every window.

train = preds[preds["month"] < "2025-01"]
tickets_train = {
    "service": "tickets", "baseline": "train", "created": TODAY, "model_hash": TICKETS_HASH,
    "source": {"repo": "Support-Ticket-Routing", "commit": commit_of(TICKETS_REPO),
               "rows": len(train), "period": f"{train['month'].min()}..{train['month'].max()}"},
    "features": {"team_mix_pred": make_profile(train["pred"], "js")},
}
save_profile(tickets_train, OUT / "tickets_train.json")

loaded = load_profile(OUT / "tickets_train.json")
f = loaded["features"]["team_mix_pred"]
pairs = []
for m in LIVE_MONTHS:
    cur = preds[preds["month"] == m]
    pairs.append((score_from_counts(f["counts"], window_counts(cur["pred"], f), "js"), js_drift(train["pred"], cur["pred"])))
gap = worst_gap(pairs)
print(f"tickets_train: {len(pairs)} months, max |profile - raw| = {gap:.1e}")
assert gap <= TOL


# ---------- recsys: the week the frozen lists were built on ----------
FROZEN_END_WEEK = 9                       # history weeks 0-9 of the window starting 2020-02-26; T0 = 2020-05-06
transactions = pd.read_parquet(ROOT / "data/raw/recsys/ingested_2020-02-26_30w/transactions.parquet",
                               columns=["article_id", "week"])
train_week = transactions[transactions["week"] == FROZEN_END_WEEK]["article_id"]

recsys_week = {
    "service": "recsys", "baseline": "training_week_of_served_table", "created": TODAY,
    "model_hash": None,                   # the Day 8 frozen table: a notebook experiment, never deployed
    "source": {"repo": "Recommendation_System", "commit": commit_of(RECSYS_REPO),
               "rows": len(train_week), "period": "week 9 of the 2020-02-26 window (the week before T0 2020-05-06)"},
    **week_profile(train_week),
}
save_profile(recsys_week, OUT / "recsys_week_profile.json")

loaded = load_profile(OUT / "recsys_week_profile.json")
f = loaded["features"]["article_id"]
saved = pd.read_parquet(PROC / "recsys/label_free_signals_day8.parquet")
pairs = []
for h in saved.index:
    week = transactions[transactions["week"] == FROZEN_END_WEEK + h]["article_id"]
    sold = set(week.astype(str))
    week_top100 = {str(a) for a in top_articles(week, 100)}
    pairs.append((score_from_counts(f["counts"], window_counts(week, f), "js"), saved.loc[h, "pop_js"]))
    pairs.append((len(week_top100 & set(loaded["top100"])) / 100, saved.loc[h, "top100_overlap"]))
    pairs.append((1 - np.mean([a in sold for a in loaded["pop30"]]), saved.loc[h, "dead_pop30"]))
gap = worst_gap(pairs)
print(f"recsys_week_profile: {len(pairs)} values (3 signals x {len(saved)} weeks), max |profile - Day 8| = {gap:.1e}")
assert gap <= TOL


# ---------- recsys: the week the DEPLOYED table was built on (what the live job compares with) ----------
# The recommender's window starts 2020-07-01; its served table uses history up to its week 11 = 2020-09-16..22,
# which is week 29 of our 2020-02-26 window.
served_start = pd.Timestamp("2020-07-01") + pd.Timedelta(days=7 * SERVED["history_end_week"])
served_week = int((served_start - pd.Timestamp("2020-02-26")).days // 7)
served_articles = transactions[transactions["week"] == served_week]["article_id"]
recsys_served = {
    "service": "recsys", "baseline": "training_week_of_served_table", "created": TODAY,
    "model_hash": SERVED["table_version"][:12],
    "source": {"repo": "Recommendation_System", "commit": commit_of(RECSYS_REPO), "rows": len(served_articles),
               "period": f"{served_start.date()}..{(served_start + pd.Timedelta(days=6)).date()} "
                         f"(the served table's history_end_week {SERVED['history_end_week']})"},
    **week_profile(served_articles),
}
save_profile(recsys_served, OUT / "recsys_served_table.json")
print(f"recsys_served_table: week {served_start.date()}, {len(served_articles):,} items sold, "
      f"table {recsys_served['model_hash']}")


# ---------- sizes ----------
print()
for path in sorted(OUT.glob("*.json")):
    print(f"{path.name:28s} {path.stat().st_size / 1024:7.1f} KB")
