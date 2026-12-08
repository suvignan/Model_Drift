"""One-off repair (Day 11): the replay ran before the fraud API logged the EXACT score (it logged round(score, 4)).
Re-score each replay row's LOGGED inputs with the same model, check that it rounds to what was logged (same model,
same inputs), and store the exact score: what the fixed API would have written.

Run with the fraud environment:
    "../Fraud Detection/ml environment/Scripts/python.exe" scripts/replay/rescore_fraud_replay.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FRAUD_REPO = Path(__file__).resolve().parents[3] / "Fraud Detection"
os.chdir(FRAUD_REPO)
sys.path.insert(0, str(FRAUD_REPO / "src"))
from sqlalchemy import select, update  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from fraud.api.db import PredictionLog, get_engine  # noqa: E402
from fraud.features.build_features import make_model_input  # noqa: E402
from fraud.utils.common import load_json, read_yaml  # noqa: E402

params = read_yaml("params.yaml")
spec = load_json(params["artifacts"]["feature_spec"])
model = XGBClassifier()
model.load_model(params["artifacts"]["model"])

engine = get_engine()
with Session(engine) as session:
    rows = session.execute(select(PredictionLog.id, PredictionLog.features, PredictionLog.score)
                           .where(PredictionLog.traffic == "replay")).all()
ids = [r.id for r in rows]
logged = np.array([r.score for r in rows])
X = make_model_input(pd.DataFrame([r.features for r in rows]), spec)
exact = model.predict_proba(X)[:, 1].astype(float)

same = np.abs(np.round(exact, 4) - logged) <= 0.5e-4 + 1e-12
print(f"{len(ids):,} replay rows | rescored rounds to the logged score: {same.mean():.2%}")
assert same.all(), "the rescored score differs from what the API logged: different model or inputs"

with Session(engine) as session, session.begin():
    session.execute(update(PredictionLog), [{"id": i, "score": s} for i, s in zip(ids, exact)])
print("exact scores stored")
