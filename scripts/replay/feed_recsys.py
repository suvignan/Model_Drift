"""Recsys feed (Day 11): what the shop's sales system would send, plus the served lists of the refreshed timeline.

1. recsys.weekly_article_sales: every article, weeks 9-29 of the 2020-02-26 window (aggregated: small).
2. recsys.purchases: individual purchases of a seeded sample of 20,000 buyers (the labels), hashed with the
   served log's HMAC key so the two tables join; label_arrived_at = t_dat + the spec's delay.
3. recsys.served_recommendations (traffic='replay'): for those customers, in every week they bought, the list
   the REFRESHED system (rebuilt each week from the 10 weeks before, as on Day 8) would have served.
4. Check: recall from Neon (served JOIN purchases) == recall of the lists written == Day 8's saved recall.

    python scripts/replay/feed_recsys.py
"""
from pathlib import Path
import hashlib
import hmac

import joblib
import numpy as np
import pandas as pd
import yaml
from dotenv import dotenv_values
from recsys.components.list_builder import age_to_bucket
from recsys.utils.metrics import score

from sqlalchemy import delete, insert, select
from sqlalchemy.orm import Session

import recsys_system as rs
from drift.db import get_engine

ROOT = Path(__file__).resolve().parents[2]
from drift.db import Purchase, ServedRecommendation, WeeklyArticleSales
from drift.spec.loader import load_spec

START, N_WEEKS = "2020-02-26", 30
TRAIN_WEEK, FIRST_EVAL, LAST = 9, 10, 29
SAMPLE, SEED = 20_000, 42
PROC = ROOT / "data/processed/recsys"
RECSYS_REPO = ROOT.parent / "Recommendation System"

P = yaml.safe_load(open(RECSYS_REPO / "params.yaml", encoding="utf-8"))
K = P["recommend"]["k"]
KEY = dotenv_values(RECSYS_REPO / ".env")["RECSYS_HASH_KEY"]        # the served log's key (never printed)
DELAY = load_spec(ROOT / "config/monitoring_spec_recsys.yaml")["labels"]["delay_days"]


def week_start(w):
    return pd.Timestamp(START) + pd.Timedelta(days=7 * int(w))


def hash_customer(customer_id):
    """Exactly the API's request_log.hash_customer."""
    return hmac.new(KEY.encode(), customer_id.encode(), hashlib.sha256).hexdigest()


# ---------- the data (Day 8's ingestion, cached) ----------
_, df, customers = rs.load_window(START, N_WEEKS)
id_of = pd.read_parquet(rs.RAW / f"ingested_{START}_{N_WEEKS}w/customer_map.parquet").set_index(
    "customer_join_idx")["customer_id"]
ages = customers.set_index("customer_join_idx")["age"]

sales = df[df["week"].between(TRAIN_WEEK, LAST)].groupby(["week", "article_id"]).size().reset_index(name="n")
eval_buyers = np.sort(df.loc[df["week"].between(FIRST_EVAL, LAST), "customer_join_idx"].unique())
sample = np.random.default_rng(SEED).choice(eval_buyers, SAMPLE, replace=False)
hashes = {int(c): hash_customer(id_of[c]) for c in sample}
purchases = df[df["customer_join_idx"].isin(sample) & df["week"].between(FIRST_EVAL, LAST)]
print(f"sales rows {len(sales):,} | sampled buyers {SAMPLE:,} of {len(eval_buyers):,} | "
      f"their purchases {len(purchases):,}", flush=True)

# ---------- the refreshed timeline, rebuilt week by week (Day 8 subtask 3); ~20 min, so cached ----------
CACHE = PROC / "feed_day11.joblib"
day8 = joblib.load(PROC / "refreshed_recall_arrays_day8.joblib")       # {week: recall per buyer, answer-key order}
served, checks = [], []
if CACHE.exists():
    served, checks = joblib.load(CACHE)
    print(f"rebuilt lists from {CACHE.name} (delete it to rebuild)", flush=True)
for w in range(FIRST_EVAL, LAST + 1) if not CACHE.exists() else []:
    history = df[(df["week"] >= w - 10) & (df["week"] <= w - 1)]
    system = rs.build_system(history, w - 1, customers, P)
    answers = rs.answer_key(df, w)
    position = {c: i for i, c in enumerate(answers.index)}
    mine = [c for c in answers.index if c in hashes]
    lists = rs.recommend(system, mine, customers, P)

    buckets = age_to_bucket(ages.loc[mine], P["features"]["age_edges"])
    for c, articles in zip(mine, lists):
        source = "personal" if c in system["own_lists"] else "age_bucket" if buckets[c] > 0 else "global"
        served.append((hashes[c], source, [int(a) for a in articles], f"replay-refreshed-w{w}", 0.0,
                       week_start(w).tz_localize("UTC").to_pydatetime(), "replay"))

    r_lists, _ = score(lists, [answers[c] for c in mine], K)
    r_day8 = day8[w][[position[c] for c in mine]]
    checks.append(pd.DataFrame({"customer_hash": [hashes[c] for c in mine], "week_start": week_start(w).date(),
                                "recall_lists": r_lists, "recall_day8": r_day8}))
    print(f"  week {w}: {len(mine):,} sampled buyers, lists vs Day 8 max gap {np.abs(r_lists - r_day8).max():.1e}",
          flush=True)
if not CACHE.exists():
    checks = pd.concat(checks, ignore_index=True)
    joblib.dump((served, checks), CACHE)

# ---------- write with the ORM (re-runnable: the feed tables are fully simulated; only replay rows of the log) ----
sales_rows = [{"week_start": week_start(w).date(), "article_id": int(a), "n": int(n)}
              for w, a, n in zip(sales["week"], sales["article_id"], sales["n"])]
purchase_rows = [{"customer_hash": hashes[int(c)], "article_id": int(a), "t_dat": pd.Timestamp(t).date(),
                  "label_arrived_at": (pd.Timestamp(t) + pd.Timedelta(days=DELAY)).tz_localize("UTC").to_pydatetime()}
                 for c, a, t in zip(purchases["customer_join_idx"], purchases["article_id"], purchases["t_dat"])]
served_rows = [dict(zip(["customer_hash", "source", "articles", "table_version", "lookup_ms", "served_at", "traffic"],
                        row)) for row in served]

neon = get_engine()
CHUNK = 20_000           # one long 640k-row transaction was cut by the server; short commits survive


def write(model, rows, clear):
    """Clear this table's simulated rows, then insert in short transactions (re-runnable: it clears first)."""
    with Session(neon) as session, session.begin():
        session.execute(clear)
    for i in range(0, len(rows), CHUNK):
        with Session(neon) as session, session.begin():
            session.execute(insert(model), rows[i:i + CHUNK])     # ORM bulk insert (batched)


write(WeeklyArticleSales, sales_rows, delete(WeeklyArticleSales))
write(Purchase, purchase_rows, delete(Purchase))
write(ServedRecommendation, served_rows, delete(ServedRecommendation).where(ServedRecommendation.traffic == "replay"))
print(f"written: {len(sales_rows):,} sales rows, {len(purchase_rows):,} purchases, {len(served_rows):,} served lists",
      flush=True)

# ---------- the check: recall from what Neon holds (served lists JOIN purchases, read back with the ORM) ----------
with neon.connect() as conn:
    lists = pd.read_sql(select(ServedRecommendation.customer_hash, ServedRecommendation.served_at,
                               ServedRecommendation.articles).where(ServedRecommendation.traffic == "replay"), conn)
    bought = pd.read_sql(select(Purchase.customer_hash, Purchase.t_dat, Purchase.article_id), conn)
lists["week_start"] = pd.to_datetime(lists["served_at"]).dt.tz_convert("UTC").dt.date
first = pd.Timestamp(START)
days = (pd.to_datetime(bought["t_dat"]) - first).dt.days
bought["week_start"] = (first + pd.to_timedelta(7 * (days // 7), unit="D")).dt.date
bought = bought.groupby(["customer_hash", "week_start"])["article_id"].agg(set).rename("bought").reset_index()
both = lists.merge(bought, on=["customer_hash", "week_start"], how="left")
both["recall_neon"] = [len(set(a[:K]) & b) / len(b) for a, b in zip(both["articles"], both["bought"])]

merged = checks.merge(both[["customer_hash", "week_start", "recall_neon"]], on=["customer_hash", "week_start"],
                      how="left")
assert merged["recall_neon"].notna().all(), "a served list found no purchases in Neon"
gap_neon = np.abs(merged["recall_neon"] - merged["recall_lists"]).max()
gap_day8 = np.abs(merged["recall_lists"] - merged["recall_day8"]).max()
print(f"{len(merged):,} customer-weeks | Neon vs lists written: max gap {gap_neon:.1e} | "
      f"lists vs Day 8 parquet: max gap {gap_day8:.1e}")
print(f"mean recall: Neon {merged['recall_neon'].mean():.6f} | Day 8 (same customers) {merged['recall_day8'].mean():.6f}")
assert gap_neon == 0
