"""Prove drift_job is read-only on the service logs and can write only in schema drift.

    python scripts/setup/check_roles.py
"""
from datetime import datetime

from sqlalchemy import delete, false, func, select, text, update
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.orm import Session

from drift.db import get_engine
from drift.db import FraudPrediction, Purchase, ServedRecommendation, TicketLabel, TicketPrediction, WeeklyArticleSales

READS = [FraudPrediction, TicketPrediction, TicketLabel, ServedRecommendation, WeeklyArticleSales, Purchase]
WRITES = {
    "INSERT fraud.prediction_log": lambda s: s.add(FraudPrediction(
        model_version="x", card_key="x", txn_time=datetime(2020, 1, 1), amt=1.0, category="x", features={},
        score=0.0, decision="approve")),
    "UPDATE tickets.predictions": lambda s: s.execute(update(TicketPrediction).where(false()).values(team="x")),
    "DELETE recsys.purchases": lambda s: s.execute(delete(Purchase).where(false())),
    "SELECT fraud.card_stats": lambda s: s.execute(text("SELECT count(*) FROM fraud.card_stats")),
}

job = get_engine("DRIFT_JOB_URL")
failures = 0
with Session(job) as session:
    print("connected as", session.execute(text("SELECT current_user")).scalar())
    for model in READS:
        rows = session.execute(select(func.count()).select_from(model)).scalar()
        print(f"  SELECT {model.__table__.schema}.{model.__table__.name:24s} ok ({rows:,} rows)")

for name, write in WRITES.items():
    with Session(job) as session:
        try:
            write(session)
            session.flush()                      # sends the INSERT now, inside the transaction
            print(f"  {name:32s} ALLOWED  <- wrong")
            failures += 1
        except ProgrammingError as error:
            print(f"  {name:32s} refused: {type(error.orig).__name__}")
        session.rollback()

with job.begin() as conn:
    conn.execute(text("CREATE TABLE IF NOT EXISTS drift.role_check (x int)"))
    conn.execute(text("DROP TABLE drift.role_check"))
print("  CREATE + DROP in schema drift      ok")

assert failures == 0, f"{failures} writes were allowed"
print("drift_job: read-only on the logs, writes only in drift: OK")
