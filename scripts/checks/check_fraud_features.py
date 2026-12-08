"""The features the API logged in Neon == the features the notebooks computed, for the same transactions.

Matched on (card, txn_time, amt): (txn_time, amt) alone is NOT unique (5 pairs of cards share one). The log keeps
only the card's HMAC, so the notebook rows get the same HMAC (fraud repo's card_key, its .env secret, never printed).
    python scripts/checks/check_fraud_features.py --traffic replay
    python scripts/checks/check_fraud_features.py --traffic live
"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from sqlalchemy import select

from dotenv import load_dotenv

from drift.db import get_engine

ROOT = Path(__file__).resolve().parents[2]
from drift.db import FraudPrediction

FEATURES = ["amt", "category", "hour", "age", "secs_since_last", "is_first_txn", "card_avg_amt_before",
            "amt_ratio", "txn_count_24h"]

parser = argparse.ArgumentParser()
parser.add_argument("--traffic", default="replay")
args = parser.parse_args()

query = select(FraudPrediction.card_key, FraudPrediction.txn_time, FraudPrediction.amt, FraudPrediction.features).where(
    FraudPrediction.traffic == args.traffic)
with get_engine().connect() as conn:
    logged = pd.read_sql(query, conn)
logged = pd.concat([logged[["card_key", "txn_time", "amt"]], pd.json_normalize(logged["features"].tolist()).add_prefix("api_")],
                   axis=1)

notebook = pd.read_parquet(ROOT / "data/processed/fraud/current.parquet")
load_dotenv(ROOT.parent / "Fraud Detection/.env")             # CARD_KEY_SECRET, for the same HMAC as the API
from fraud.api.card_key import card_key  # noqa: E402

keys = {cc: card_key(int(cc)) for cc in notebook["cc_num"].unique()}
notebook["card_key"] = notebook["cc_num"].map(keys)
merged = logged.merge(notebook, left_on=["card_key", "txn_time", "amt"],
                      right_on=["card_key", "trans_date_trans_time", "amt"], how="left")
assert len(merged) == len(logged), "a logged row matched more than one notebook row"
assert merged["category"].notna().all(), "a logged row has no match in the notebook data"

worst = {}
for f in FEATURES:
    api = merged["api_" + f]
    nb = merged[f]
    if f == "category":
        worst[f] = int((api != nb.astype(str)).sum())
    else:
        api, nb = api.astype(float).to_numpy(), nb.astype(float).to_numpy()
        assert (np.isnan(api) == np.isnan(nb)).all(), f"{f}: NaN in one and not the other"
        worst[f] = float(np.nanmax(np.abs(api - nb) / np.maximum(np.abs(nb), 1))) if len(api) else 0.0

print(f"{len(merged):,} {args.traffic} rows matched to the notebook data")
for f, gap in worst.items():
    print(f"  {f:22s} max relative gap {gap:.1e}")
assert all(gap < 1e-9 for gap in worst.values())
print("logged features == notebook features: OK")
