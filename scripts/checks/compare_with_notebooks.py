"""Parity: the package must reproduce what the notebooks saved. Runs locally on the real data, not in CI.

    python scripts/checks/compare_with_notebooks.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from drift.metrics.distances import js_drift
from drift.metrics.nulls import block_null
from drift.metrics.performance import pooled_macro_f1
from drift.metrics.psi import psi, score_from_counts
from drift.metrics.thresholds import (apply_persistence, apply_prior_explainer, feature_level, judge_signal,
                                      window_level, window_verdict)
from drift.profiles.profile import bin_counts_numeric, bucket_ids, make_profile
from drift.spec.loader import load_spec

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data/processed"
CONFIG = ROOT / "config"
FRAUD_REPO = ROOT.parent / "Fraud Detection"

FEATURE_KIND = {"amt": "psi", "age": "psi", "secs_since_last": "psi", "card_avg_amt_before": "psi",
                "amt_ratio": "psi", "hour": "psi", "txn_count_24h": "psi", "category": "js", "is_first_txn": "js"}
TOP_FEATURES = ["amt", "category", "hour"]


def same_frame(new, old, name, atol=1e-9):
    pd.testing.assert_frame_equal(new, old, atol=atol, check_exact=False)
    print(f"{name} parity: OK")


# ---------- fraud data ----------
reference = pd.read_parquet(PROC / "fraud/reference.parquet")
val = pd.read_parquet(PROC / "fraud/val.parquet")
current = pd.read_parquet(PROC / "fraud/current.parquet")
MONTHS = sorted(current["month"].unique())
windows = {"val": val}
for m in MONTHS:
    windows[m] = current[current["month"] == m]


# ---------- Day 3: the drift table ----------
rows = []
for feature, kind in FEATURE_KIND.items():
    row = {"feature": feature, "score": kind.upper()}
    for name, window in windows.items():
        if kind == "psi":
            row[name], _ = psi(reference[feature], window[feature])
        else:
            row[name] = js_drift(reference[feature], window[feature])
    rows.append(row)
day3 = pd.DataFrame(rows)
same_frame(day3, pd.read_parquet(PROC / "fraud/drift_scores_day3.parquet"), "day3 drift table")


# ---------- Day 4: month-block null and the level table ----------
ref_month = reference["trans_date_trans_time"].dt.to_period("M").astype(str)
old_null = pd.read_parquet(PROC / "fraud/null_month.parquet")
block_rows = []
for month in sorted(ref_month.unique()):
    mask = (ref_month == month).to_numpy()
    row = {"month": month}
    for feature, kind in FEATURE_KIND.items():
        profile = make_profile(reference[feature], kind)
        ids = bucket_ids(reference[feature], profile)
        row[feature] = block_null(ids, profile["counts"], mask, kind)
    block_rows.append(row)
day4_null = pd.DataFrame(block_rows).set_index("month")
same_frame(day4_null, old_null[list(FEATURE_KIND)], "day4 month-block null")

thr = json.load(open(CONFIG / "thresholds_fraud.json"))["features"]
scores = day3.set_index("feature")
window_names = list(windows)
partial = []
for m in MONTHS:
    times = windows[m]["trans_date_trans_time"]
    if times.dt.date.nunique() < 0.9 * times.dt.days_in_month.iloc[0]:
        partial.append(m)

levels = pd.DataFrame(index=list(FEATURE_KIND), columns=window_names)
for feature in FEATURE_KIND:
    for name in window_names:
        levels.loc[feature, name] = feature_level(scores.loc[feature, name], thr[feature]["amber"], thr[feature]["red"])
window_row = {}
for name in window_names:
    alerting = {f: levels.loc[f, name] for f in FEATURE_KIND if thr[f]["alert"]}
    lvl = window_level(alerting, TOP_FEATURES)
    if name in partial:
        lvl = lvl + " (partial, no alert)"
    window_row[name] = lvl
levels.loc["WINDOW"] = pd.Series(window_row)
levels = levels.rename(index={"card_avg_amt_before": "card_avg_amt_before (monitor only)"}).astype(str)
same_frame(levels, pd.read_parquet(PROC / "fraud/levels_day4.parquet").astype(str), "day4 levels")


# ---------- Day 9: fraud replay ----------
fraud_spec = load_spec(CONFIG / "monitoring_spec_fraud.yaml")
fraud_sigs = {sig["name"]: sig for sig in fraud_spec["signals"]}
N_REF = len(reference)
CUTOFF = 0.90

scores_ref = pd.read_parquet(PROC / "fraud/scores_reference.parquet")
scores_val = pd.read_parquet(PROC / "fraud/scores_val.parquet")
scores_cur = pd.read_parquet(PROC / "fraud/scores_current.parquet")
score_ref_month = scores_ref["trans_date_trans_time"].dt.strftime("%Y-%m")
score_cur_month = scores_cur["trans_date_trans_time"].dt.strftime("%Y-%m")
val_scores = scores_val["score"].values
N_VAL = len(scores_val)

deciles = np.quantile(val_scores, np.linspace(0, 1, 11))
tail = np.quantile(val_scores, [0.95, 0.99, 0.995, 0.999])
score_edges = np.unique(np.concatenate([deciles, tail, [CUTOFF]]))
score_edges[0], score_edges[-1] = -np.inf, np.inf


def score_psi_tail(base_scores, window_scores):
    base = bin_counts_numeric(base_scores, score_edges)
    window = bin_counts_numeric(window_scores, score_edges)
    return score_from_counts(base, window, "psi")


val_y = scores_val["is_fraud"].values
val_alert = val_scores >= CUTOFF
VAL_TPR = (val_alert & (val_y == 1)).sum() / (val_y == 1).sum()
VAL_FPR = (val_alert & (val_y == 0)).sum() / (val_y == 0).sum()
performance = pd.read_parquet(PROC / "fraud/performance_day5.parquet").set_index("window")
allowed = set(json.load(open(FRAUD_REPO / "models/feature_spec.json"))["categories"])
month_rows = current["month"].value_counts().to_dict()
ref_month_rows = reference["trans_date_trans_time"].dt.strftime("%Y-%m")


def fraud_contracts(window):
    in_set = set(window["category"].astype(str)) <= allowed
    in_range = window["amt"].between(0, 57898).all()
    tail_share = (window["amt"] > 1491.65).mean()
    return bool(in_set and in_range and tail_share <= 0.0025)


fraud_rows = []
previous = {}
for m in MONTHS:
    last_year = m.replace("2020", "2019")
    window_scores = scores_cur.loc[score_cur_month == m, "score"].values
    fraud_rate = scores_cur.loc[score_cur_month == m, "is_fraud"].values.mean()
    alert_rate = (window_scores >= CUTOFF).mean()
    perf = performance.loc[m]
    caught = fraud_rate * VAL_TPR
    exp_prec = caught / (caught + (1 - fraud_rate) * VAL_FPR)

    values = {name: float(scores.loc[name, m]) for name in FEATURE_KIND}
    values["score_psi_tail"] = score_psi_tail(val_scores, window_scores)
    values["alert_rate_change"] = alert_rate / fraud_sigs["alert_rate_change"]["baseline"] - 1
    values["recall"] = {"value": perf["recall"], "hi": perf["recall_hi"], "events": int(perf["n_frauds"]),
                        "amber_floor": fraud_sigs["recall"]["amber_floor"], "red_floor": fraud_sigs["recall"]["red_floor"]}
    values["precision_vs_expected"] = {"value": perf["precision"], "hi": perf["precision_hi"],
                                       "events": int(perf["n_frauds"]), "amber_floor": exp_prec,
                                       "red_floor": exp_prec - 0.15}

    judged = {}
    for name, sig in fraud_sigs.items():
        n_ref = N_VAL if sig["layer"] == "score" else N_REF
        same_period = None
        if name == "score_psi_tail":
            same_period = score_psi_tail(scores_ref.loc[score_ref_month == last_year, "score"].values, window_scores)
        elif sig.get("seasonal_explainer") and sig["layer"] == "input":
            same_period, _ = psi(reference.loc[ref_month_rows == last_year, name], windows[m][name])
        judged[name] = judge_signal(sig, values.get(name), month_rows[m], n_ref, same_period)

    judged = apply_persistence(fraud_spec, judged, previous)
    judged = apply_prior_explainer(fraud_spec, judged)
    previous = {name: lvl for name, (lvl, _) in judged.items()}
    verdict, reasons = window_verdict(fraud_spec, judged, fraud_contracts(windows[m]))
    fraud_rows.append({"window": m, "level": verdict, "reasons": reasons})

fraud_replay = pd.DataFrame(fraud_rows).set_index("window")
same_frame(fraud_replay, pd.read_parquet(PROC / "fraud/replay_day9.parquet"), "day9 fraud replay")


# ---------- Day 9: tickets replay ----------
tickets_spec = load_spec(CONFIG / "monitoring_spec_tickets.yaml")
for sig in tickets_spec["signals"]:
    if sig.get("source") == "request_metrics":
        sig["active"] = False              # Day 9 ran before the router logged these (switched on Day 11)
ticket_sigs = {sig["name"]: sig for sig in tickets_spec["signals"]}
preds = pd.read_parquet(PROC / "tickets/router_preds_day9.parquet")
TICKET_MONTHS = sorted(preds["month"].unique())
LIVE_MONTHS = [m for m in TICKET_MONTHS if m >= "2025-01"]
REVIEW_THRESH = 0.6
xxxx_share = preds.groupby("month")["has_xxxx"].mean()
train_preds = preds[preds["month"] < "2025-01"]["pred"]

ticket_rows = []
previous = {}
for m in LIVE_MONTHS:
    i = TICKET_MONTHS.index(m)
    ref = preds[preds["month"].isin(TICKET_MONTHS[i - 2:i])]
    cur = preds[preds["month"] == m]

    f1, lo, hi, _ = pooled_macro_f1(preds["label"], preds["pred"], preds["month"], m, min_labels=100)

    values = {
        "team_mix_pred": js_drift(ref["pred"], cur["pred"]),
        "conf": psi(ref["conf"], cur["conf"])[0],
        "text_len": psi(ref["text_len"], cur["text_len"])[0],
        "review_rate_change": (cur["conf"] < REVIEW_THRESH).mean() / (ref["conf"] < REVIEW_THRESH).mean() - 1,
        "team_mix_vs_train": js_drift(train_preds, cur["pred"]),
        "macro_f1": {"value": f1, "hi": hi, "events": len(cur), "amber_floor": ticket_sigs["macro_f1"]["amber_floor"],
                     "red_floor": ticket_sigs["macro_f1"]["red_floor"]},
    }
    judged = {}
    for name, sig in ticket_sigs.items():
        if not sig.get("active", True) or sig["kind"] == "auc":
            continue
        judged[name] = judge_signal(sig, values.get(name), len(cur), len(ref))
    judged = apply_persistence(tickets_spec, judged, previous)
    previous = {name: lvl for name, (lvl, _) in judged.items()}
    verdict, reasons = window_verdict(tickets_spec, judged, bool(xxxx_share[m] >= 0.25))
    ticket_rows.append({"window": m, "level": verdict, "reasons": reasons})

tickets_replay = pd.DataFrame(ticket_rows).set_index("window")
same_frame(tickets_replay, pd.read_parquet(PROC / "tickets/replay_day9.parquet"), "day9 tickets replay")


# ---------- Day 9: recsys replays ----------
recsys_spec = load_spec(CONFIG / "monitoring_spec_recsys.yaml")
recsys_sigs = {sig["name"]: sig for sig in recsys_spec["signals"]}
frozen_signals = pd.read_parquet(PROC / "recsys/label_free_signals_day8.parquet")
frozen_scores = pd.read_parquet(PROC / "recsys/frozen_week_scores_day8.parquet")
weekly_null = pd.read_parquet(PROC / "recsys/weekly_null_day8.parquet")
refreshed_signals = weekly_null[weekly_null["first_day"].astype(str) >= "2020-05-06"].reset_index(drop=True)
refreshed_signals.index = range(1, len(refreshed_signals) + 1)
refreshed_scores = pd.read_parquet(PROC / "recsys/refreshed_week_scores_day8.parquet")


def replay_recsys(signals, lifts, buyers):
    rows = []
    previous = {}
    for h in signals.index:
        values = {
            "pop_js": signals.loc[h, "pop_js"],
            "top100_overlap": signals.loc[h, "top100_overlap"],
            "dead_pop30": round(signals.loc[h, "dead_pop30"], 9),
            "cold_article_share": signals.loc[h, "cold_art"] if "cold_art" in signals else None,
            "lift_over_popularity": {"value": lifts.loc[h], "events": int(buyers.loc[h])},
        }
        judged = {}
        for name in values:
            judged[name] = judge_signal(recsys_sigs[name], values[name], n=1, n_ref=1)
        judged = apply_persistence(recsys_spec, judged, previous)
        previous = {name: lvl for name, (lvl, _) in judged.items()}
        verdict, reasons = window_verdict(recsys_spec, judged, contracts_ok=True)
        rows.append({"h": h, "level": verdict, "lift": round(lifts.loc[h], 2), "reasons": reasons})
    return pd.DataFrame(rows).set_index("h")


frozen = replay_recsys(frozen_signals, frozen_scores["lift_frozen"], frozen_scores["buyers"])
same_frame(frozen, pd.read_parquet(PROC / "recsys/replay_frozen_day9.parquet"), "day9 recsys frozen replay")
refreshed = replay_recsys(refreshed_signals, refreshed_scores["lift_refreshed"], frozen_scores["buyers"])
same_frame(refreshed, pd.read_parquet(PROC / "recsys/replay_refreshed_day9.parquet"), "day9 recsys refreshed replay")

print("all parity checks: OK")


# ---------- Day 10: the same replays through the adapters + evaluate_window ----------
from drift.adapters import FraudAdapter, ParquetSource, RecsysAdapter, TicketsAdapter  # noqa: E402
from drift.components.evaluate import evaluate_window, summarize  # noqa: E402


def replay_through(adapter, spec, starts, step):
    rows = []
    previous = {}
    for start in starts:
        results = evaluate_window(adapter, spec, start, start + step, previous)
        previous = {r["signal"]: r["level"] for r in results}
        level, reasons = summarize(spec, results)
        rows.append({"level": level, "reasons": reasons})
    return pd.DataFrame(rows)


def same_levels(new, old, name):
    pd.testing.assert_frame_equal(new.reset_index(drop=True), old[["level", "reasons"]].reset_index(drop=True))
    print(f"{name} through adapters: OK")


PROFILES = ROOT / "profiles"
# The adapter's logical tables, built from the notebook files (all labels known, as in the Day 9 replay)
fraud_frames = {"predictions": current.assign(score=scores_cur["score"].to_numpy()), "labels": scores_cur}
fraud_adapter = FraudAdapter(ParquetSource(time_cols={"predictions": "trans_date_trans_time",
                                                      "labels": "trans_date_trans_time"}, frames=fraud_frames),
                             PROFILES, contracts=fraud_spec["data_contracts"])
starts = [pd.Timestamp(m + "-01") for m in MONTHS]
same_levels(replay_through(fraud_adapter, fraud_spec, starts, pd.DateOffset(months=1)), fraud_replay, "day9 fraud replay")

tickets_adapter = TicketsAdapter(ParquetSource(time_cols={"log": "month", "labels": "month"},
                                               frames={"log": preds, "labels": preds}), PROFILES,
                                 contracts=tickets_spec["data_contracts"])
starts = [pd.Timestamp(m + "-01") for m in LIVE_MONTHS]
same_levels(replay_through(tickets_adapter, tickets_spec, starts, pd.DateOffset(months=1)), tickets_replay,
            "day9 tickets replay")

recsys_adapter = RecsysAdapter(ParquetSource(ROOT / "data/raw/recsys/ingested_2020-02-26_30w", {"transactions": "t_dat"}),
                               ParquetSource(PROC / "recsys", {}), PROFILES)
starts = [pd.Timestamp(d) for d in frozen_scores["first_day"]]
same_levels(replay_through(recsys_adapter, recsys_spec, starts, pd.Timedelta(days=7)), frozen, "day9 recsys frozen replay")

print("all adapter replays: OK")
