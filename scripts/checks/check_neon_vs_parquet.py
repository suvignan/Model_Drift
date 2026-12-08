"""The whole chain: API -> Neon log -> SQL -> metrics gives the SAME results as the notebook files.

evaluate_window on the replayed fraud months, twice:
  NeonSource (read as drift_job, traffic='replay')   vs   ParquetSource on the same 80 cards' notebook rows
at two moments: as_of = window end (no labels yet) and as_of = end + 61 days (labels arrived).

    python scripts/checks/check_neon_vs_parquet.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

from drift.db import get_engine

ROOT = Path(__file__).resolve().parents[2]
from drift.adapters import FraudAdapter, NeonSource, ParquetSource
from drift.adapters.fraud import NEON_TABLES
from drift.components.evaluate import evaluate_window, summarize
from drift.spec.loader import load_spec

PROC = ROOT / "data/processed/fraud"
TIME = "trans_date_trans_time"
CARDS, SEED = 80, 42                     # the same sample as scripts/replay/replay_fraud.py

spec = load_spec(ROOT / "config/monitoring_spec_fraud.yaml")
delay = pd.Timedelta(days=spec["labels"]["delay_days"])

# The notebook rows of the replayed cards, with the notebook's scores (the API now logs the exact score too)
test_cards = pd.read_parquet(ROOT.parent / "Fraud Detection/data/interim/ingested_test.parquet", columns=["cc_num"])
chosen = np.random.default_rng(SEED).choice(np.sort(test_cards["cc_num"].unique()), size=CARDS, replace=False)
current = pd.read_parquet(PROC / "current.parquet")
scores = pd.read_parquet(PROC / "scores_current.parquet")
mine = current["cc_num"].isin(chosen).to_numpy()
predictions = current[mine].assign(score=scores.loc[mine, "score"].to_numpy())
labels = scores[mine][[TIME, "is_fraud"]].assign(score=predictions["score"].to_numpy())
labels["label_arrived_at"] = (labels[TIME] + delay).dt.tz_localize("UTC")

parquet = FraudAdapter(ParquetSource(time_cols={"predictions": TIME, "labels": TIME},
                                     label_cols={"labels": "label_arrived_at"},
                                     frames={"predictions": predictions, "labels": labels}),
                       ROOT / "profiles", contracts=spec["data_contracts"])
neon = FraudAdapter(NeonSource(get_engine("DRIFT_JOB_URL"), NEON_TABLES, traffic="replay"),
                    ROOT / "profiles", contracts=spec["data_contracts"])

rows = []
for month in sorted(predictions["month"].unique()):
    start = pd.Timestamp(month + "-01")
    end = start + pd.DateOffset(months=1)
    for moment, as_of in [("window end", end), ("+61 days", end + pd.Timedelta(days=61))]:
        a = evaluate_window(neon, spec, start, end, as_of=as_of)
        b = evaluate_window(parquet, spec, start, end, as_of=as_of)
        for x, y in zip(a, b):
            assert x["signal"] == y["signal"]
            same_level = x["level"] == y["level"]
            gap = 0.0 if x["value"] is None and y["value"] is None else abs(x["value"] - y["value"])
            rows.append({"month": month, "as_of": moment, "signal": x["signal"], "level": x["level"],
                         "same_level": same_level, "value_gap": gap})
        rows.append({"month": month, "as_of": moment, "signal": "WINDOW", "level": summarize(spec, a)[0],
                     "same_level": summarize(spec, a)[0] == summarize(spec, b)[0], "value_gap": 0.0})

table = pd.DataFrame(rows)
window = table[table["signal"] == "WINDOW"].pivot(index="month", columns="as_of", values="level")
labels_seen = table[table["signal"] == "recall"].pivot(index="month", columns="as_of", values="level")
print("window level (Neon == parquet):\n", window.to_string())
print("\nrecall level:\n", labels_seen.to_string())
print(f"\n{len(table)} checks | all levels identical: {table['same_level'].all()} | "
      f"max value gap {table['value_gap'].max():.1e}")
assert table["same_level"].all() and table["value_gap"].max() < 1e-9
