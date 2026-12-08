"""Live proof (Day 11): 50 transactions to the DEPLOYED fraud API on Render, written with traffic='live'.

Cards outside the replay sample whose history in Neon is still the seeded one (end of the train file), each
sending its first test-period transactions in time order, so the logged features can be compared with the
notebook's (scripts/checks/check_fraud_features.py --traffic live).

Run with the fraud environment (card keys need the fraud repo's .env):
    "../Fraud Detection/ml environment/Scripts/python.exe" scripts/checks/live_smoke_fraud.py
"""
import os
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FRAUD_REPO = ROOT.parent / "Fraud Detection"
URL = "https://fraud-detection-ozfn.onrender.com"
CARDS, PER_CARD, SEED = 5, 10, 7

os.chdir(FRAUD_REPO)
sys.path.insert(0, str(FRAUD_REPO / "src"))
from sqlalchemy import select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from fraud.api.card_key import card_key  # noqa: E402
from fraud.api.db import CardStats, PredictionLog, get_engine  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts/replay"))
from replay_fraud import sample_cards, to_request  # noqa: E402

test = pd.read_parquet(FRAUD_REPO / "data/interim/ingested_test.parquet",
                       columns=["cc_num", "trans_date_trans_time", "amt", "category", "dob"])
end_of_train = pd.read_parquet(FRAUD_REPO / "data/interim/ingested_train.parquet",
                               columns=["trans_date_trans_time"])["trans_date_trans_time"].max()
replayed, _ = sample_cards(80)

# Cards whose state is still the seeded one and that never appear in the log
with Session(get_engine()) as session:
    untouched = {k for (k,) in session.execute(select(CardStats.card_key).where(CardStats.last_txn_time <= end_of_train))}
    logged = {k for (k,) in session.execute(select(PredictionLog.card_key).distinct())}
candidates = [cc for cc in np.sort(test["cc_num"].unique()) if cc not in set(replayed)
              and card_key(int(cc)) in untouched and card_key(int(cc)) not in logged]
chosen = np.random.default_rng(SEED).choice(candidates, size=CARDS, replace=False)
rows = (test[test["cc_num"].isin(chosen)].sort_values(["cc_num", "trans_date_trans_time"])
        .groupby("cc_num").head(PER_CARD))
print(f"{len(rows)} live transactions, {CARDS} untouched cards, to {URL}", flush=True)

with httpx.Client(base_url=URL, timeout=180) as client:
    started = time.perf_counter()
    print("health:", client.get("/health").json(), f"({time.perf_counter() - started:.0f} s, wakes a sleeping instance)")
    ms = []
    for row in rows.itertuples():                    # one card after another, each in time order
        t = time.perf_counter()
        r = client.post("/predict", json=to_request(row))
        assert r.status_code == 200, r.text
        ms.append((time.perf_counter() - t) * 1000)
print(f"sent {len(ms)}: median {np.median(ms):.0f} ms, p95 {np.percentile(ms, 95):.0f} ms")
