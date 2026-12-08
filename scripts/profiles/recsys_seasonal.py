"""Recsys seasonal check: did the weeks that set the thresholds also spike one year earlier?

Same one-week-stale signals as Day 8 (week w vs week w-1), on the year 2018-09-26..2019-09-24, built with the
recommender's own ingestion (same dedup, same week numbering). Week w here = week w of the Day 8 year - 52 weeks.

    python scripts/profiles/recsys_seasonal.py
"""
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from recsys.components.data_ingestion import DataIngestion
from recsys.components.list_builder import top_articles
from recsys.entity.config_entity import get_ingestion_config
from scipy.spatial.distance import jensenshannon

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/recsys"
PROC = ROOT / "data/processed/recsys"
FILLER = 30


def load_year(start_date, weeks=52):
    config = replace(get_ingestion_config(), transactions_file=RAW / "transactions_train.parquet",
                     customers_file=RAW / "customers.parquet", articles_file=RAW / "articles.parquet",
                     window_start=date.fromisoformat(start_date), window_weeks=weeks,
                     expected_window_rows=None, expected_after_dedup=None,
                     output_dir=RAW / f"ingested_{start_date}_{weeks}w")
    artifact = DataIngestion(config).run()
    return pd.read_parquet(artifact.transactions_path, columns=["t_dat", "article_id", "week"])


def bucketed(counts, top):
    in_top = counts.reindex(top, fill_value=0)
    other = counts.drop(top, errors="ignore").sum()
    return np.append(in_top.to_numpy(), other)


def one_week_stale(year_df):
    """Day 8 cell 7b: every week vs the week before it."""
    rows = []
    for w in range(1, 52):
        prev_rows = year_df[year_df["week"] == w - 1]
        cur_rows = year_df[year_df["week"] == w]
        prev_counts = prev_rows["article_id"].value_counts()
        cur_counts = cur_rows["article_id"].value_counts()
        top1000 = prev_counts.nlargest(1000).index
        ref = bucketed(prev_counts, top1000)
        cur = bucketed(cur_counts, top1000)
        rows.append({
            "week": w,
            "first_day": cur_rows["t_dat"].min().date(),
            "top100_overlap": len(set(top_articles(prev_rows["article_id"], 100))
                                  & set(top_articles(cur_rows["article_id"], 100))) / 100,
            "pop_js": jensenshannon(ref / ref.sum(), cur / cur.sum(), base=2),
            "dead_pop30": 1 - np.isin(top_articles(prev_rows["article_id"], FILLER), cur_counts.index.to_numpy()).mean(),
        })
    return pd.DataFrame(rows).set_index("week")


# 1. Last year's weekly signals (the same function as Day 8, checked against Day 8's saved year first)
this_year = pd.read_parquet(PROC / "weekly_null_day8.parquet")
check = one_week_stale(load_year("2019-09-25"))
pd.testing.assert_frame_equal(check[this_year.columns.drop("rows")].reset_index(drop=True),
                              this_year[this_year.columns.drop("rows")].reset_index(drop=True), atol=1e-12)
print("same function as Day 8: OK")

last_year = one_week_stale(load_year("2018-09-26"))
last_year.to_parquet(PROC / "weekly_null_2018_19_day10.parquet")

# 2. The weeks beyond amber this year, next to the same week one year earlier
LINES = {"pop_js": (0.2056, 0.2301, "high"), "top100_overlap": (0.310, 0.285, "low"),
         "dead_pop30": (0.0333, 0.0667, "high")}


def beyond(value, signal):
    amber, red, direction = LINES[signal]
    value = round(value, 9)
    if direction == "high":
        return "red" if value >= red else "amber" if value >= amber else "green"
    return "red" if value <= red else "amber" if value <= amber else "green"


rows = []
for w in this_year.index:
    for signal in LINES:
        now = beyond(this_year.loc[w, signal], signal)
        if now == "green":
            continue
        rows.append({"week": w, "first_day": this_year.loc[w, "first_day"], "signal": signal,
                     "value": round(this_year.loc[w, signal], 3), "level": now,
                     "last_year_day": last_year.loc[w, "first_day"],
                     "last_year_value": round(last_year.loc[w, signal], 3),
                     "last_year_level": beyond(last_year.loc[w, signal], signal)})
table = pd.DataFrame(rows)
print(table.to_string(index=False))


# 3. The Day 9 refreshed-twin replay again, through the package, now with last year's same week
from drift.metrics.thresholds import apply_persistence, judge_signal, window_verdict  # noqa: E402
from drift.spec.loader import load_spec  # noqa: E402

spec = load_spec(ROOT / "config/monitoring_spec_recsys.yaml")
sigs = {sig["name"]: sig for sig in spec["signals"]}
refreshed = this_year[this_year["first_day"].astype(str) >= "2020-05-06"]
lifts = pd.read_parquet(PROC / "refreshed_week_scores_day8.parquet")["lift_refreshed"]
buyers = pd.read_parquet(PROC / "frozen_week_scores_day8.parquet")["buyers"]

rows = []
previous = {}
for h, week in enumerate(refreshed.index, start=1):
    judged = {}
    for name in ["pop_js", "top100_overlap", "dead_pop30"]:
        value = round(refreshed.loc[week, name], 9) if name == "dead_pop30" else refreshed.loc[week, name]
        judged[name] = judge_signal(sigs[name], value, n=1, n_ref=1, last_year=last_year.loc[week, name])
    judged["lift_over_popularity"] = judge_signal(sigs["lift_over_popularity"],
                                                  {"value": lifts.loc[h], "events": int(buyers.loc[h])}, 1, 1)
    judged = apply_persistence(spec, judged, previous)
    previous = {name: lvl for name, (lvl, _) in judged.items()}
    level, reasons = window_verdict(spec, judged, contracts_ok=True)
    rows.append({"h": h, "first_day": refreshed.loc[week, "first_day"], "level": level, "reasons": reasons})

replay = pd.DataFrame(rows).set_index("h")
replay.to_parquet(PROC / "replay_refreshed_day10.parquet")
print()
print(replay[replay["level"] != "green"].to_string())
print("red weeks:", (replay["level"] == "red").sum(), "of", len(replay))
