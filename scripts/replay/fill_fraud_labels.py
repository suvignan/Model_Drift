"""The fraud label feed (simulated): fill true_label and label_arrived_at = txn_time + the spec's delay
for the replayed rows, with one ORM bulk UPDATE by primary key. Re-runnable.

    python scripts/replay/fill_fraud_labels.py
"""
from pathlib import Path
import pandas as pd
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from drift.db import get_engine

ROOT = Path(__file__).resolve().parents[2]
from dotenv import load_dotenv

from drift.db import FraudPrediction
from drift.spec.loader import load_spec

TIME = "trans_date_trans_time"
delay = pd.Timedelta(days=load_spec(ROOT / "config/monitoring_spec_fraud.yaml")["labels"]["delay_days"])  # 60
truth = pd.read_parquet(ROOT.parent / "Fraud Detection/data/interim/ingested_test.parquet",
                        columns=["cc_num", TIME, "amt", "is_fraud"])
# Match on the card too: (txn_time, amt) alone is not unique. The log keeps the card's HMAC, so compute the same one
load_dotenv(ROOT.parent / "Fraud Detection/.env")             # CARD_KEY_SECRET (never printed)
from fraud.api.card_key import card_key  # noqa: E402

truth["card_key"] = truth["cc_num"].map({cc: card_key(int(cc)) for cc in truth["cc_num"].unique()})

neon = get_engine()
with Session(neon) as session:
    logged = session.execute(select(FraudPrediction.id, FraudPrediction.card_key, FraudPrediction.txn_time,
                                    FraudPrediction.amt)
                             .where(FraudPrediction.traffic == "replay")).all()
logged = pd.DataFrame(logged, columns=["id", "card_key", TIME, "amt"]).merge(truth, on=["card_key", TIME, "amt"],
                                                                             how="left")
assert logged["is_fraud"].notna().all(), "a replayed row has no true label in the test file"
assert logged["id"].is_unique, "a replayed row matched more than one test transaction"

updates = [{"id": int(r.id), "true_label": int(r.is_fraud),
            "label_arrived_at": (getattr(r, TIME) + delay).tz_localize("UTC").to_pydatetime()}
           for r in logged.itertuples()]
with Session(neon) as session, session.begin():
    session.execute(update(FraudPrediction), updates)          # ORM bulk UPDATE, matched on the primary key

with Session(neon) as session:
    rows, labelled, frauds = session.execute(
        select(func.count(), func.count(FraudPrediction.true_label), func.sum(FraudPrediction.true_label))
        .where(FraudPrediction.traffic == "replay")).one()
print(f"labels filled: {len(updates):,} replay rows, arriving {delay.days} days after each transaction")
print(f"replay rows {rows:,} | labelled {labelled:,} | frauds {frauds}")
assert rows == labelled
