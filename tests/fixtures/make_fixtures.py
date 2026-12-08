"""Tiny, seeded, fake data for the tests: same column names and file names as the real logs, no real data.

    python tests/fixtures/make_fixtures.py      (outputs are committed together with this script)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from drift.profiles.profile import bin_counts_categorical, bin_counts_numeric, make_profile, save_profile

HERE = Path(__file__).resolve().parent
CATEGORIES = ["entertainment", "food_dining", "gas_transport", "grocery_net", "grocery_pos", "health_fitness", "home",
              "kids_pets", "misc_net", "misc_pos", "personal_care", "shopping_net", "shopping_pos", "travel"]
CUTOFF = 0.90


def fake_transactions(n, month, seed):
    """n fake card transactions in one month: the 9 model features, a score and a label."""
    rng = np.random.default_rng(seed)
    amt = rng.lognormal(3.5, 0.6, n)
    card_avg = rng.lognormal(3.5, 0.3, n)
    secs = rng.exponential(30_000, n)
    secs[rng.random(n) < 0.05] = np.nan                    # first transaction of a card: no previous one
    start = pd.Timestamp(month + "-01")
    return pd.DataFrame({
        "trans_date_trans_time": start + pd.to_timedelta(np.sort(rng.uniform(0, 28 * 86400, n)), unit="s"),
        "amt": amt,
        "category": rng.choice(CATEGORIES, n),
        "hour": rng.integers(0, 24, n),
        "age": rng.normal(46, 17, n).round(),
        "secs_since_last": secs,
        "is_first_txn": np.isnan(secs).astype(int),
        "card_avg_amt_before": card_avg,
        "amt_ratio": amt / card_avg,
        "txn_count_24h": rng.poisson(2, n),
        "score": rng.beta(0.3, 8, n),
        "is_fraud": (rng.random(n) < 0.02).astype(int),
        "month": month,
    })


LABEL_DELAY = pd.Timedelta(days=60)          # fraud labels arrive 60 days after the transaction


def save_window(window, folder):
    """The adapter's two logical tables: predictions (inputs + score) and labels (with their arrival time)."""
    folder.mkdir(parents=True, exist_ok=True)
    window.drop(columns=["is_fraud"]).to_parquet(folder / "predictions.parquet", index=False)
    labels = window[["trans_date_trans_time", "score", "is_fraud"]].copy()
    labels["label_arrived_at"] = (labels["trans_date_trans_time"] + LABEL_DELAY).dt.tz_localize("UTC")
    labels.to_parquet(folder / "labels.parquet", index=False)


# ---------- fraud ----------
reference = fake_transactions(3000, "2020-01", seed=1)
current = fake_transactions(1000, "2021-01", seed=2)
shifted = current.copy()
shifted["amt"] = shifted["amt"] * 1.3                    # the drift the tests must catch

save_window(current, HERE / "fraud")
save_window(shifted, HERE / "fraud_shift")

profiles = HERE / "profiles"
profiles.mkdir(exist_ok=True)
kinds = {"amt": "psi", "age": "psi", "secs_since_last": "psi", "card_avg_amt_before": "psi", "amt_ratio": "psi",
         "hour": "psi", "txn_count_24h": "psi", "category": "js", "is_first_txn": "js"}
fraud_reference = {"service": "fraud", "baseline": "reference", "source": {"rows": len(reference)}, "features": {}}
for feature, kind in kinds.items():
    fraud_reference["features"][feature] = make_profile(reference[feature], kind)
save_profile(fraud_reference, profiles / "fraud_reference.json")

val_scores = reference["score"].to_numpy()
edges = np.unique(np.concatenate([np.quantile(val_scores, np.linspace(0, 1, 11)), [CUTOFF]]))
edges[0], edges[-1] = -np.inf, np.inf
alert = val_scores >= CUTOFF
y = reference["is_fraud"].to_numpy() == 1
save_profile({"service": "fraud", "baseline": "val", "source": {"rows": len(reference)}, "cutoff": CUTOFF,
              "tpr": float((alert & y).sum() / y.sum()), "fpr": float((alert & ~y).sum() / (~y).sum()),
              "alert_rate": float(alert.mean()),
              "features": {"score": {"kind": "psi", "edges": edges, "counts": bin_counts_numeric(val_scores, edges)}}},
             profiles / "fraud_val_scores.json")
save_profile({"service": "fraud", "baseline": "same_month_in_reference", "source": {"rows": 0}, "features": {}},
             profiles / "fraud_seasonal.json")

# ---------- tickets: the router's log (no text) ----------
rng = np.random.default_rng(3)
TEAMS = ["Credit reporting", "Debt collection", "Credit card", "Mortgage", "Student loan"]
rows = []
for month, n in [("2025-01", 150), ("2025-02", 150), ("2025-03", 200)]:
    label = rng.choice(TEAMS, n, p=[0.5, 0.2, 0.15, 0.1, 0.05])
    right = rng.random(n) < 0.8
    pred = np.where(right, label, rng.choice(TEAMS, n))
    rows.append(pd.DataFrame({"month": month, "label": label, "pred": pred, "conf": rng.beta(6, 2, n),
                              "text_len": rng.lognormal(5, 0.5, n).round(), "has_xxxx": rng.random(n) < 0.6}))
tickets = pd.concat(rows, ignore_index=True)
(HERE / "tickets").mkdir(exist_ok=True)
tickets.drop(columns="label").to_parquet(HERE / "tickets/log.parquet", index=False)
labels = tickets[["month", "label", "pred"]].copy()
labels["label_arrived_at"] = (pd.to_datetime(labels["month"]) + pd.Timedelta(days=14)).dt.tz_localize("UTC")
labels.to_parquet(HERE / "tickets/labels.parquet", index=False)
train = tickets[tickets["month"] < "2025-03"]
save_profile({"service": "tickets", "baseline": "train", "source": {"rows": len(train)},
              "features": {"team_mix_pred": make_profile(train["pred"], "js")}}, profiles / "tickets_train.json")

# ---------- recsys: 4 weeks of purchases and the weekly lift ----------
rng = np.random.default_rng(4)
weeks = []
for week in range(4):
    popular = np.arange(100 + 10 * week, 160 + 10 * week)          # the best sellers move a little every week
    articles = np.where(rng.random(400) < 0.7, rng.choice(popular, 400), rng.integers(100, 400, 400))
    weeks.append(pd.DataFrame({"t_dat": pd.Timestamp("2020-05-06") + pd.Timedelta(days=7 * week)
                               + pd.to_timedelta(rng.integers(0, 7, 400), unit="D"),
                               "customer_join_idx": rng.integers(1, 200, 400), "article_id": articles, "week": week}))
transactions = pd.concat(weeks, ignore_index=True)
(HERE / "recsys").mkdir(exist_ok=True)
transactions.to_parquet(HERE / "recsys/transactions.parquet", index=False)

train_week = transactions[transactions["week"] == 0]["article_id"]
order = train_week.value_counts()
order = order.rename_axis("article_id").reset_index(name="count").sort_values(["count", "article_id"],
                                                                              ascending=[False, True])
top = [str(a) for a in order["article_id"]]
save_profile({"service": "recsys", "baseline": "training_week_of_served_table", "source": {"rows": len(train_week)},
              "top100": top[:100], "pop30": top[:30],
              "features": {"article_id": {"kind": "js", "cats": top, "counts": bin_counts_categorical(train_week, top)}}},
             profiles / "recsys_week_profile.json")

pd.DataFrame({"first_day": [pd.Timestamp("2020-05-06") + pd.Timedelta(days=7 * w) for w in range(1, 4)],
              "buyers": [25000, 25000, 25000], "lift_frozen": [3.1, 1.9, 1.8]}).to_parquet(
    HERE / "recsys/frozen_week_scores_day8.parquet", index=False)

print("fixtures written to", HERE)
