"""Ticket replay (Day 11): a seeded sample of complaints per month, Jan-May 2025, through the real router API,
each row keeping its complaint date as created_at. Then the labels in tickets.ticket_labels, arriving the spec's
labels.delay_days later. All database work is the ORM (src/drift/db.py); the API calls run in the router's
environment (scripts/replay/send_tickets.py).

    python scripts/replay/replay_tickets.py --per-month 3000
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
from sqlalchemy import delete, insert, select
from sqlalchemy.orm import Session

from drift.db import get_engine

ROOT = Path(__file__).resolve().parents[2]
from drift.db import TicketLabel, TicketPrediction
from drift.spec.loader import load_spec

TEXT, LABEL, DATE = "Consumer complaint narrative", "label", "Date received"
MONTHS = ["2025-01", "2025-02", "2025-03", "2025-04", "2025-05"]
SEED = 42
ROUTER_PYTHON = ROOT.parent / "Support Ticket Routing/nlp/Scripts/python.exe"


def sample(per_month):
    tickets = pd.concat([pd.read_parquet(ROOT / f"data/raw/tickets/{s}.parquet") for s in ["val", "test"]],
                        ignore_index=True)
    tickets["month"] = tickets[DATE].dt.strftime("%Y-%m")
    parts = []
    for i, month in enumerate(MONTHS):
        rows = tickets[tickets["month"] == month]
        parts.append(rows.sample(min(per_month, len(rows)), random_state=SEED + i))
    return pd.concat(parts).sort_values(DATE)


def send(rows, folder):
    """The router's own process sends them; returns row -> request_id."""
    todo, out = Path(folder) / "todo.parquet", Path(folder) / "sent.parquet"
    rows.rename(columns={TEXT: "text", DATE: "date"})[["text", "date"]].to_parquet(todo)
    subprocess.run([str(ROUTER_PYTHON), str(ROOT / "scripts/replay/send_tickets.py"), str(todo), str(out)], check=True)
    return pd.read_parquet(out).set_index("row")


parser = argparse.ArgumentParser()
parser.add_argument("--per-month", type=int, default=3000)
args = parser.parse_args()

delay = pd.Timedelta(days=load_spec(ROOT / "config/monitoring_spec_tickets.yaml")["labels"]["delay_days"])
rows = sample(args.per_month)
print(f"{len(rows):,} tickets: {rows['month'].value_counts().sort_index().to_dict()} | labels after {delay.days} days",
      flush=True)

neon = get_engine()
with Session(neon) as session, session.begin():          # re-runnable: earlier replay rows go first (labels first)
    replayed = select(TicketPrediction.request_id).where(TicketPrediction.traffic == "replay")
    session.execute(delete(TicketLabel).where(TicketLabel.request_id.in_(replayed)))
    removed = session.execute(delete(TicketPrediction).where(TicketPrediction.traffic == "replay")).rowcount
print("removed", removed, "earlier replay rows", flush=True)

# The router saves its row AFTER answering and only logs a failed insert (routing must never depend on the
# database), so check which rows really arrived and send the missing tickets again.
done, todo = [], rows
with tempfile.TemporaryDirectory() as folder:
    for attempt in range(1, 4):
        sent = send(todo, folder)
        with Session(neon) as session:
            stored = {str(i) for i in session.scalars(
                select(TicketPrediction.request_id).where(TicketPrediction.traffic == "replay"))}
        arrived = sent["request_id"].isin(stored)
        done.append(sent[arrived])
        print(f"round {attempt}: sent {len(sent):,}, stored {arrived.sum():,}", flush=True)
        if arrived.all():
            break
        todo = todo.loc[sent.index[~arrived]]
done = pd.concat(done)

rows = rows[[DATE, LABEL, "month"]].join(done, how="inner")
arrives = (rows[DATE] + delay).dt.tz_localize("UTC")
labels = [{"request_id": rid, "true_team": team, "label_arrived_at": when.to_pydatetime()}
          for rid, team, when in zip(rows["request_id"], rows[LABEL], arrives)]
with Session(neon) as session, session.begin():
    session.execute(insert(TicketLabel), labels)            # ORM bulk insert (batched)
rows.to_parquet(ROOT / "data/processed/tickets/replay_sample_day11.parquet")
print(f"replayed {len(rows):,} tickets, labels written (arrive {delay.days} days after the complaint)")
