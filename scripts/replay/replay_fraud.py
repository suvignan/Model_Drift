"""Fraud replay (Day 11): the test period of a seeded sample of CARDS, every transaction of each card in time
order, through the real API in-process (FastAPI TestClient, HISTORY_BACKEND=neon, ALLOW_REPLAY=1).

Cards, not rows: a card's features depend on its earlier transactions, so a random-row sample would give
wrong txn_count_24h / secs_since_last. Each worker process takes whole cards, so per-card order is kept.

Run from anywhere (it switches to the fraud repo, whose .env has DATABASE_URL and CARD_KEY_SECRET):
    python scripts/replay/replay_fraud.py --cards 80 --workers 6
    python scripts/replay/replay_fraud.py --cards 80 --workers 6 --repair    (after an interrupted run)
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FRAUD_REPO = ROOT.parent / "Fraud Detection"
SEED = 42


def setup_fraud_env():
    os.chdir(FRAUD_REPO)                       # the API reads params.yaml, models/ and .env relative to here
    os.environ["HISTORY_BACKEND"] = "neon"
    os.environ["ALLOW_REPLAY"] = "1"           # only this local process; never set on Render
    sys.path.insert(0, str(FRAUD_REPO / "src"))


def sample_cards(n_cards):
    test = pd.read_parquet(FRAUD_REPO / "data/interim/ingested_test.parquet",
                           columns=["cc_num", "trans_date_trans_time", "amt", "category", "dob", "is_fraud"])
    cards = np.sort(test["cc_num"].unique())
    chosen = np.random.default_rng(SEED).choice(cards, size=n_cards, replace=False)
    rows = test[test["cc_num"].isin(chosen)].sort_values(["cc_num", "trans_date_trans_time"])
    return chosen, rows


def reseed(chosen):
    """Put the chosen cards back to their state at the end of the train file (2020-06-21), and remove any
    earlier replay rows of theirs, so the replay can be re-run and always starts from the same history."""
    from sqlalchemy import delete, insert
    from sqlalchemy.orm import Session

    from fraud.api.card_key import card_key
    from fraud.api.db import CardStats, PredictionLog, RecentTransaction, create_tables, get_engine

    window = pd.Timedelta("24h")
    train = pd.read_parquet(FRAUD_REPO / "data/interim/ingested_train.parquet",
                            columns=["cc_num", "trans_date_trans_time", "amt"])
    train = train[train["cc_num"].isin(chosen)].rename(columns={"trans_date_trans_time": "txn_time"})
    keys = {cc: card_key(int(cc)) for cc in chosen}
    train["card_key"] = train["cc_num"].map(keys)

    # the same aggregation as fraud.api.seed
    stats = train.groupby("card_key").agg(txn_count=("amt", "size"), amt_total=("amt", "sum"),
                                          last_txn_time=("txn_time", "max")).reset_index()
    end_of_train = pd.read_parquet(FRAUD_REPO / "data/interim/ingested_train.parquet",
                                   columns=["trans_date_trans_time"])["trans_date_trans_time"].max()
    recent = train.loc[train["txn_time"] > end_of_train - window, ["card_key", "txn_time", "amt"]]

    engine = get_engine()
    create_tables(engine)
    with Session(engine) as session, session.begin():
        key_list = list(keys.values())
        session.execute(delete(PredictionLog).where(PredictionLog.card_key.in_(key_list),
                                                    PredictionLog.traffic == "replay"))
        session.execute(delete(RecentTransaction).where(RecentTransaction.card_key.in_(key_list)))
        session.execute(delete(CardStats).where(CardStats.card_key.in_(key_list)))
        session.execute(insert(CardStats), stats.to_dict("records"))
        if len(recent):
            session.execute(insert(RecentTransaction), recent.to_dict("records"))
    print(f"reseeded {len(stats)} cards to their state at {end_of_train}", flush=True)


def to_request(row):
    return {"cc_num": int(row.cc_num), "trans_date_trans_time": row.trans_date_trans_time.isoformat(sep=" "),
            "amt": float(row.amt), "category": row.category, "dob": str(row.dob)[:10]}


THREADS = 8       # per worker: each thread owns whole cards (per-card order kept); Neon round trips overlap


def is_logged(request):
    """Did this transaction's row land? (A commit can succeed and the error come after it.)"""
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from fraud.api.db import PredictionLog, get_engine

    with Session(get_engine()) as session:
        return session.execute(select(PredictionLog.id).where(
            PredictionLog.traffic == "replay", PredictionLog.amt == request["amt"],
            PredictionLog.txn_time == pd.Timestamp(request["trans_date_trans_time"]).to_pydatetime())).first() is not None


def post_with_retry(client, request, attempts=5):
    """A network blip (seen: DNS lookups of the Neon host failing) must not kill an hour-long replay.
    The log row and the card's state are written in ONE transaction, but the commit can succeed and the error
    arrive afterwards (seen: 8 rows written twice). So before resending, check whether the row is already there."""
    for attempt in range(1, attempts + 1):
        try:
            if attempt > 1 and is_logged(request):
                return
            response = client.post("/predict", json=request, headers={"X-Replay": "1"})
            assert response.status_code == 200, response.text
            return
        except AssertionError:
            raise                                   # a real API error: stop
        except Exception as error:                  # database / network error raised through the TestClient
            if attempt == attempts:
                raise
            print(f"  retry {attempt} after {type(error).__name__}", flush=True)
            time.sleep(10 * attempt)


def repair(chosen):
    """Clean the log so a --resume run ends exactly right:
    - replay rows of cards OUTSIDE the sample (left by small timing runs) are deleted;
    - cards with a row logged twice have a double-counted history, so their rows go and they are reseeded."""
    from sqlalchemy import delete, func, select
    from sqlalchemy.orm import Session

    from fraud.api.card_key import card_key
    from fraud.api.db import PredictionLog, get_engine

    keys = {card_key(int(cc)): cc for cc in chosen}
    with Session(get_engine()) as session, session.begin():
        foreign = session.execute(delete(PredictionLog).where(
            PredictionLog.traffic == "replay", PredictionLog.card_key.not_in(list(keys)))).rowcount
        doubled = session.scalars(
            select(PredictionLog.card_key).where(PredictionLog.traffic == "replay")
            .group_by(PredictionLog.card_key, PredictionLog.txn_time, PredictionLog.amt)
            .having(func.count() > 1)).all()
    print(f"repair: deleted {foreign} rows of cards outside the sample; {len(set(doubled))} cards written twice",
          flush=True)
    if doubled:
        reseed([keys[k] for k in set(doubled)])     # deletes their replay rows and resets their history


def already_logged():
    """(txn_time, amt) of replay rows already in the log; unique in the Sparkov test period."""
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from fraud.api.db import PredictionLog, get_engine

    with Session(get_engine()) as session:
        done = session.execute(select(PredictionLog.txn_time, PredictionLog.amt)
                               .where(PredictionLog.traffic == "replay")).all()
    return pd.DataFrame(done, columns=["trans_date_trans_time", "amt"])


def replay_cards(rows):
    """One worker: its own API instance (model + DB pool); THREADS threads, each with its own cards in time order."""
    setup_fraud_env()
    from concurrent.futures import ThreadPoolExecutor

    from fastapi.testclient import TestClient

    from fraud.api.main import app

    started = time.perf_counter()
    card_ids = rows["cc_num"].unique()

    def one_thread(cards):
        # one TestClient per thread: a single client handles one request at a time (measured: threads sharing
        # a client ran no faster than one stream). The app, model and connection pool are shared.
        with TestClient(app) as client:
            for row in rows[rows["cc_num"].isin(cards)].itertuples():
                post_with_retry(client, to_request(row))
        return len(cards)

    with ThreadPoolExecutor(THREADS) as threads:
        list(threads.map(one_thread, np.array_split(card_ids, min(THREADS, len(card_ids)))))
    seconds = time.perf_counter() - started
    print(f"  pid {os.getpid()}: {len(rows)} rows, {len(card_ids)} cards in {seconds / 60:.1f} min", flush=True)
    return len(rows), seconds


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cards", type=int, default=160)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true",
                        help="keep what is logged and send only the rest (no reseed): after an interrupted run")
    parser.add_argument("--repair", action="store_true",
                        help="--resume, after removing other cards' rows and redoing any card written twice")
    args = parser.parse_args()

    setup_fraud_env()
    chosen, rows = sample_cards(args.cards)
    print(f"{args.cards} cards, {len(rows):,} transactions, "
          f"{rows.groupby(rows['trans_date_trans_time'].dt.strftime('%Y-%m')).size().to_dict()}", flush=True)
    if args.repair:
        repair(chosen)
    if args.resume or args.repair:
        # each card's logged rows are its EARLIEST ones (time order, one transaction per row + state update),
        # so dropping them leaves each card's remaining rows in order, starting from its saved state
        done = already_logged()
        rows = rows.merge(done.assign(done=True), how="left", on=["trans_date_trans_time", "amt"])
        rows = rows[rows["done"].isna()].drop(columns="done")
        print(f"resume: {len(done):,} already logged, {len(rows):,} to send", flush=True)
    else:
        reseed(chosen)

    groups = [rows[rows["cc_num"].isin(part)] for part in np.array_split(chosen, args.workers)]
    started = time.perf_counter()
    with Pool(args.workers) as pool:
        done = pool.map(replay_cards, [g for g in groups if len(g)])
    total = sum(n for n, _ in done)
    seconds = time.perf_counter() - started
    print(f"replayed {total:,} transactions in {seconds / 60:.1f} min "
          f"({seconds / total * 1000:.0f} ms each overall, {args.workers} workers)")
