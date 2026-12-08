"""Storage budget (Day 11): rows, size and bytes per row of every table the drift project uses, from Neon.

    python scripts/setup/storage_budget.py
"""
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from drift.db import get_engine
from drift.db import LOGS, OWN_TABLES

LIMIT_MB = 512                     # Neon free plan: 0.5 GB per project (check the console for your plan)

with Session(get_engine()) as session:
    total_db = session.execute(text("SELECT pg_database_size(current_database())")).scalar()
    print(f"database: {total_db / 1e6:.1f} MB of {LIMIT_MB} MB ({total_db / 1e6 / LIMIT_MB:.1%})\n")
    for model in LOGS + OWN_TABLES:
        table = model.__table__
        name = f"{table.schema}.{table.name}"
        rows = session.execute(select(func.count()).select_from(model)).scalar()
        size = session.execute(text("SELECT pg_total_relation_size(:t)"), {"t": name}).scalar()
        per_row = f"{size / rows:5.0f} B/row" if rows else "   (empty)"
        print(f"  {name:32s} {rows:9,} rows {size / 1e6:7.1f} MB  {per_row}")
