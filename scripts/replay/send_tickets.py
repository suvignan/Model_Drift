"""Send tickets through the real router API in-process (TestClient, ALLOW_REPLAY=1). Called by replay_tickets.py.

Runs in the ROUTER's environment (it needs the router's code and model):
    "../Support Ticket Routing/nlp/Scripts/python.exe" scripts/replay/send_tickets.py in.parquet out.parquet
in.parquet: columns text, date. out.parquet: row, request_id, status.
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROUTER = Path(__file__).resolve().parents[3] / "Support Ticket Routing"
THREADS = 16       # the router opens one connection per insert: many requests in flight hide that latency

todo = pd.read_parquet(sys.argv[1])
os.chdir(ROUTER)
sys.path.insert(0, str(ROUTER))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROUTER / ".env")
os.environ["ALLOW_REPLAY"] = "1"                   # this local process only; never set on Render
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


def one_thread(part):
    out = []
    with TestClient(app) as client:                # one client per thread: a client serves one request at a time
        for index, text, date in zip(part.index, part["text"], part["date"]):
            when = pd.Timestamp(date).tz_localize("UTC").isoformat()       # the complaint's own date, not today
            r = client.post("/predict", json={"text": text}, headers={"X-Replay": "1", "X-Replay-Time": when})
            assert r.status_code in (200, 413), r.text
            out.append({"row": index, "request_id": r.json()["request_id"], "status": r.status_code})
    return out


with ThreadPoolExecutor(THREADS) as pool:
    parts = [todo.loc[index] for index in np.array_split(todo.index, THREADS)]
    sent = [r for part in pool.map(one_thread, parts) for r in part]
pd.DataFrame(sent).to_parquet(sys.argv[2])
