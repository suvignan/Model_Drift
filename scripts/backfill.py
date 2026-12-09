"""Backfill drift.reports with history, marked so it never mixes with real runs (trigger = backfill, no emails).

  notebook  the Day 9 replays on the FULL data (all labels known, as the notebooks saw them), one row per window,
            as_of = the window's end. Check: the levels equal the Day 9 replay tables.
  log       the real job (drift_job.run) over the Day 11 replayed logs in Neon, week by week, with historical as_of
            dates: point-in-time labels, the current and the matured window each week.

Safe to rerun: the unique constraints turn a second run into updates (row counts are printed before and after).

    python scripts/backfill.py              # both kinds
    python scripts/backfill.py --kind log
"""
import argparse
from pathlib import Path

import pandas as pd
from sqlalchemy import func, select

from drift.adapters import FraudAdapter, ParquetSource, RecsysAdapter, TicketsAdapter
from drift.components.drift_job import run
from drift.components.evaluate import evaluate_window, summarize
from drift.components.store import NeonStore
from drift.db import Report, Run, SignalValue, get_engine
from drift.run import neon_adapters
from drift.spec.loader import load_spec

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
PROFILES = ROOT / "profiles"
spec_of = {s: load_spec(ROOT / f"config/monitoring_spec_{s}.yaml") for s in ["fraud", "tickets", "recsys"]}


def counts(engine):
    with engine.connect() as conn:
        return {t.__tablename__: conn.execute(select(func.count()).select_from(t)).scalar()
                for t in [Run, Report, SignalValue]}


# ---------- kind 1: the notebooks' replays ----------

def notebook_adapters():
    """The Day 9 replays' data, read through the adapters (the same frames scripts/checks/compare_with_notebooks.py uses)."""
    current = pd.read_parquet(PROC / "fraud/current.parquet")
    scores = pd.read_parquet(PROC / "fraud/scores_current.parquet")
    fraud = FraudAdapter(ParquetSource(time_cols={"predictions": "trans_date_trans_time", "labels": "trans_date_trans_time"},
                                       frames={"predictions": current.assign(score=scores["score"].to_numpy()),
                                               "labels": scores}),
                         PROFILES, contracts=spec_of["fraud"]["data_contracts"])
    preds = pd.read_parquet(PROC / "tickets/router_preds_day9.parquet")
    tickets = TicketsAdapter(ParquetSource(time_cols={"log": "month", "labels": "month"},
                                           frames={"log": preds, "labels": preds}),
                             PROFILES, contracts=spec_of["tickets"]["data_contracts"])
    sales = ParquetSource(ROOT / "data/raw/recsys/ingested_2020-02-26_30w", {"transactions": "t_dat"})
    frozen_scores = pd.read_parquet(PROC / "recsys/frozen_week_scores_day8.parquet")
    refreshed_scores = frozen_scores[["first_day", "buyers"]].join(
        pd.read_parquet(PROC / "recsys/refreshed_week_scores_day8.parquet")["lift_refreshed"])
    frozen = RecsysAdapter(sales, ParquetSource(PROC / "recsys", {}), PROFILES)
    refreshed = RecsysAdapter(sales, ParquetSource(frames={"frozen_week_scores_day8": refreshed_scores}), PROFILES,
                              lift_column="lift_refreshed", rolling=True)       # rebuilt every week (Day 8)

    months = lambda first, last: [pd.Timestamp(m) for m in pd.date_range(first, last, freq="MS")]   # noqa: E731
    weeks = [pd.Timestamp(d) for d in frozen_scores["first_day"]]
    month, week = pd.DateOffset(months=1), pd.Timedelta(days=7)
    return [  # (service name in drift.reports, spec, adapter, window starts, step, Day 9 table)
        ("fraud", "fraud", fraud, months("2020-06-01", "2020-12-01"), month, PROC / "fraud/replay_day9.parquet"),
        ("tickets", "tickets", tickets, months("2025-01-01", "2025-05-01"), month, PROC / "tickets/replay_day9.parquet"),
        ("recsys", "recsys", refreshed, weeks, week, PROC / "recsys/replay_refreshed_day9.parquet"),
        ("recsys_frozen", "recsys", frozen, weeks, week, PROC / "recsys/replay_frozen_day9.parquet"),
    ]


def backfill_notebook(store):
    tickets_day9 = {**spec_of["tickets"], "signals": [{**s, "active": s.get("source") != "request_metrics"}
                                                      for s in spec_of["tickets"]["signals"]]}   # not logged on Day 9
    for service, spec_name, adapter, starts, step, day9 in notebook_adapters():
        spec = tickets_day9 if spec_name == "tickets" else spec_of[spec_name]
        previous, prev_level, levels = {}, None, []
        for start in starts:
            end = start + step
            run_id = store.start_run("backfill", end, None, dry_run=False)
            results = evaluate_window(adapter, spec, start, end, previous)
            level, reasons = summarize(spec, results)
            store.save_report(run_id, service, (start, end), end, results, level, reasons, prev_level, "notebook")
            store.finish_run(run_id, "ok")
            previous, prev_level = {r["signal"]: r["level"] for r in results}, level
            levels.append(level)
        same = levels == pd.read_parquet(day9)["level"].tolist()
        print(f"notebook {service:14s} {len(levels):2d} windows | levels == Day 9 replay table: {same}")
        assert same


# ---------- kind 2: the real job over the replayed logs ----------

LOG_RANGES = {"fraud": ("2020-07-01", "2021-03-03"), "tickets": ("2025-02-05", "2025-06-18"),
              "recsys": ("2020-05-13", "2020-09-23")}            # Wednesdays, until the last labels have arrived


def backfill_log(engine, store):
    adapters = neon_adapters(engine, spec_of, PROFILES, traffic="replay", recsys_rolling=True)
    for service, (first, last) in LOG_RANGES.items():
        dates = pd.date_range(first, last, freq="7D")
        for as_of in dates:
            for attempt in range(3):                   # Neon over a home network drops now and then: a rerun is safe
                statuses = run({service: spec_of[service]}, {service: adapters[service]}, store, None, as_of,
                               trigger="backfill", dry_run=False, replay_kind="log")
                if statuses[service] == "ok":
                    break
            assert statuses[service] == "ok", statuses
        print(f"log      {service:14s} {len(dates):2d} weekly runs ({first}..{last})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["notebook", "log", "both"], default="both")
    args = parser.parse_args()
    engine = get_engine("DRIFT_JOB_URL")
    store = NeonStore(engine)
    print("rows before:", counts(engine))
    if args.kind in ("notebook", "both"):
        backfill_notebook(store)
    if args.kind in ("log", "both"):
        backfill_log(engine, store)
    print("rows after: ", counts(engine))
