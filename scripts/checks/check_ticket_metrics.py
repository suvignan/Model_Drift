"""Ticket metric parity (Day 11): for 100 replayed val tickets, the oov_rate / n_tokens the router LOGGED in Neon
equal the Day 7 notebook's text_signals, computed with the router's own TF-IDF analyzer. Exact.

    python scripts/checks/check_ticket_metrics.py      (after scripts/replay/replay_tickets.py)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sqlalchemy import select

from drift.db import TicketPrediction, get_engine

ROOT = Path(__file__).resolve().parents[2]
ROUTER = ROOT.parent / "Support Ticket Routing"
TEXT = "Consumer complaint narrative"
sys.path.insert(0, str(ROUTER))
from src.serving import load_bundle  # noqa: E402
from src.text import clean_text  # noqa: E402

bundle = load_bundle(yaml.safe_load(open(ROUTER / "params.yaml"))["serving"], root=ROUTER)
analyzer = bundle.vec.build_analyzer()      # Day 7 cell 21: the exact tokenisation the model uses
vocab = bundle.vec.vocabulary_


def text_signals(raw):
    """Day 7 notebook cell 22 (n_tokens, oov_rate), unchanged."""
    toks = analyzer(clean_text(raw))
    n_tokens = len(toks)
    oov_count = sum(tok not in vocab for tok in toks)
    return {"n_tokens": n_tokens, "oov_rate": (oov_count / n_tokens) if n_tokens else np.nan}


sample = pd.read_parquet(ROOT / "data/processed/tickets/replay_sample_day11.parquet")
val = pd.read_parquet(ROOT / "data/raw/tickets/val.parquet")
picked = sample[sample.index.isin(val.index) & sample["month"].isin(["2025-01", "2025-02"])].head(100)

with get_engine().connect() as conn:
    logged = pd.read_sql(select(TicketPrediction.request_id, TicketPrediction.n_tokens, TicketPrediction.oov_rate)
                         .where(TicketPrediction.request_id.in_(picked["request_id"].tolist())), conn)
logged["request_id"] = logged["request_id"].astype(str)

expected = pd.DataFrame([text_signals(val.loc[i, TEXT]) for i in picked.index], index=picked["request_id"].values)
merged = logged.set_index("request_id").join(expected, rsuffix="_day7")
assert len(merged) == len(picked), "a picked ticket is missing from Neon"
same_n = (merged["n_tokens"] == merged["n_tokens_day7"]).all()
gap = np.nanmax(np.abs(merged["oov_rate"].astype(float) - merged["oov_rate_day7"]))
print(f"{len(merged)} val tickets | n_tokens identical: {same_n} | oov_rate max gap vs Day 7: {gap:.1e}")
assert same_n and gap == 0
