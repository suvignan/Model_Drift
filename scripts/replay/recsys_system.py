"""Day 8's recommender wrappers, copied UNCHANGED from notebooks/recsys/08_recsys_decay.ipynb (cells 6, 9, 10),
so scripts can rebuild the same weekly systems. Paths as in the notebook."""
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from implicit.als import AlternatingLeastSquares

from recsys.components.data_ingestion import DataIngestion
from recsys.components.list_builder import age_bucket_top10, age_to_bucket, fill_up, last_week_top, repurchase_lists
from recsys.components.model_evaluation import column_to_article_array, warm_lists
from recsys.components.model_trainer import build_map, build_matrix
from recsys.entity.config_entity import get_ingestion_config

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/recsys"


def load_window(start_date, weeks):
    """Run the recommender's OWN ingestion on a window we choose. Returns (artifact, transactions, customers)."""
    # 1. The repo's config (read from ITS params.yaml + schema.yaml)
    config = get_ingestion_config()

    # 2. A copy with our changes
    config = replace(
        config,
        transactions_file=RAW / "transactions_train.parquet",    # our hard links to the same files
        customers_file=RAW / "customers.parquet",
        articles_file=RAW / "articles.parquet",
        window_start=date.fromisoformat(start_date),
        window_weeks=weeks,
        expected_window_rows=None,                               # those counts belong to the 12-week snapshot
        expected_after_dedup=None,
        output_dir=RAW / f"ingested_{start_date}_{weeks}w",      # a cache: safe to delete, it gets rebuilt
    )

    # 3. Run the stage (it saves 4 parquet files and returns a receipt = the artifact)
    artifact = DataIngestion(config).run()

    # 4. Read back what we need
    transactions = pd.read_parquet(artifact.transactions_path)
    customers = pd.read_parquet(artifact.customers_path, columns=["customer_join_idx", "age"])
    return artifact, transactions, customers


def build_system(history, history_end_week, customers, P, als_parts=None):
    """Everything the served system needs, built from `history` only.
    Returns a dict: own_lists (repurchase), als_parts, last_week_list, bucket_lists.
    als_parts=None -> fit a new ALS on `history`; given -> reuse it (subtask 4: frozen ALS + fresh lists)."""
    k = P["recommend"]["k"]
    edges = P["features"]["age_edges"]

    # 1. Repurchase: each customer's own articles, newest first, at most repurchase_max
    own_lists = repurchase_lists(history, P["recommend"]["repurchase_max"])

    # 2. Popularity: the best sellers of the LAST history week (30 of them; the first 10 = the global list)
    last_week_list = last_week_top(history, history_end_week, P["recommend"]["filler_candidates"])
    global_top = last_week_list[:k]

    # 3. Age buckets: top 10 per bucket, filled up to 10 from the global list; bucket 0 (unknown age) = global
    buckets = age_bucket_top10(history, customers, history_end_week, edges, k)
    bucket_lists = {0: global_top}
    for bucket in range(1, len(edges)):
        bucket_lists[bucket] = fill_up(buckets.get(bucket, []), global_top, k)

    # 4. ALS: only fitted when none was given
    if als_parts is None:
        # customer x article matrix of "times bought", then the frozen ALS settings
        customer_map = build_map(history["customer_join_idx"])     # customer id -> row number (1..N)
        article_map = build_map(history["article_id"])             # article id  -> column number (1..M)
        matrix = build_matrix(history, customer_map, article_map)

        model = AlternatingLeastSquares(
            factors=P["als"]["factors"],
            regularization=P["als"]["regularization"],
            iterations=P["als"]["iterations"],
            alpha=P["als"]["alpha"],
            random_state=P["als"]["random_state"],
            use_gpu=False,
        )
        model.fit(matrix, show_progress=False)

        # The 4 things the repo's als_recommend needs, in its order
        als_parts = (model.user_factors, model.item_factors, customer_map, column_to_article_array(article_map))

    return {
        "history_end_week": history_end_week,
        "own_lists": own_lists,
        "als_parts": als_parts,
        "last_week_list": last_week_list,
        "bucket_lists": bucket_lists,
    }


def recommend(system, customer_ids, customers, P):
    """Final top-k per customer, in the order of customer_ids.
    warm (has own purchases in the history) -> own purchases + ALS filler (the repo's warm_lists)
    cold (no purchases in the history)      -> the list of their age bucket (0 = unknown age = global)"""
    k = P["recommend"]["k"]
    own_lists = system["own_lists"]

    # 1. Split the customers: warm = has a repurchase list
    warm_ids = []
    cold_ids = []
    for customer in customer_ids:
        if customer in own_lists:
            warm_ids.append(customer)
        else:
            cold_ids.append(customer)

    # 2. Warm: the repo's own function (own purchases first, then ALS's top 30 fill up to k)
    #    Only for customers the ALS model knows. In the hybrid (subtask 4) ALS is older than the lists,
    #    so a warm customer can be missing from it: they get own purchases + this week's popularity.
    #    (Parity, frozen and refreshed: ALS and lists share one history, so nobody is missing.)
    customer_map = system["als_parts"][2]
    als_ids = []
    no_als_ids = []
    for customer in warm_ids:
        if customer in customer_map:
            als_ids.append(customer)
        else:
            no_als_ids.append(customer)
    recommendations = warm_lists(als_ids, own_lists, system["als_parts"], k, P["recommend"]["filler_candidates"])
    for customer in no_als_ids:
        recommendations[customer] = fill_up(own_lists[customer], system["last_week_list"], k)

    # 3. Cold: age -> bucket -> that bucket's list
    ages = customers.set_index("customer_join_idx")["age"]
    cold_buckets = age_to_bucket(ages.loc[cold_ids], P["features"]["age_edges"])
    for customer in cold_ids:
        recommendations[customer] = system["bucket_lists"][cold_buckets[customer]]

    # 4. One list per customer, same order as customer_ids
    return [recommendations[customer] for customer in customer_ids]


def answer_key(transactions, week):
    """The customers who bought in `week`, each with the array of articles they bought (Day 3 answer key)."""
    week_rows = transactions[transactions["week"] == week]
    return week_rows.groupby("customer_join_idx")["article_id"].unique()
