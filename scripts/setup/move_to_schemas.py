"""One-off (Day 11): move the fraud and ticket tables out of `public` into their projects' own schemas, so the
shared Neon database has exactly four: fraud, tickets, recsys, drift.

All in one transaction. Each moved table leaves a same-name VIEW in public, so the APIs still deployed with the
old code keep working (Postgres inserts / updates / upserts through a single-table view) until they are redeployed.

    python scripts/setup/move_to_schemas.py               # move + compatibility views
    python scripts/setup/move_to_schemas.py --drop-views  # after BOTH APIs are redeployed: public becomes empty
"""
import argparse

from sqlalchemy import text

from drift.db import get_engine

MOVES = {"prediction_log": "fraud", "card_stats": "fraud", "recent_transactions": "fraud", "predictions": "tickets"}

parser = argparse.ArgumentParser()
parser.add_argument("--drop-views", action="store_true")
args = parser.parse_args()


def kind(conn, schema, name):
    """'table', 'view' or None."""
    relkind = conn.execute(text("SELECT c.relkind FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                                "WHERE n.nspname = :s AND c.relname = :t"), {"s": schema, "t": name}).scalar()
    return {"r": "table", "v": "view"}.get(relkind)


with get_engine().begin() as conn:
    for table, schema in MOVES.items():
        if args.drop_views:
            if kind(conn, "public", table) == "view":
                conn.execute(text(f'DROP VIEW public."{table}"'))
                print(f"dropped view public.{table}")
            continue
        conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))
        if kind(conn, "public", table) == "table":
            conn.execute(text(f'ALTER TABLE public."{table}" SET SCHEMA "{schema}"'))    # data, indexes, sequence move
            conn.execute(text(f'CREATE VIEW public."{table}" AS SELECT * FROM "{schema}"."{table}"'))
            print(f"moved public.{table} -> {schema}.{table} (+ compatibility view in public)")
        else:
            print(f"{schema}.{table}: already moved")
