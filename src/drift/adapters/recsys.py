"""Recsys: a week of purchases vs the week the served lists were built on; lift arrives a week later."""
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import bindparam, select

from drift.adapters.base import register
from drift.db import Purchase, ServedRecommendation, WeeklyArticleSales
from drift.metrics.psi import score_from_counts
from drift.profiles.profile import bin_counts_categorical, load_profile, window_counts

FILLER = 30                  # the served popularity list (filler candidates)
K = 10                       # list length (recommender params.yaml recommend.k)
WEEK = pd.Timedelta(days=7)

# The only queries NeonSource may run. The sales feed and the purchases come from the shop (no traffic column);
# the served log has one, so replayed lists never mix with live ones.
_s, _p, _r = WeeklyArticleSales, Purchase, ServedRecommendation
NEON_TABLES = {
    "transactions": {"select": select(_s.week_start.label("t_dat"), _s.article_id, _s.n), "time": "t_dat"},
    "purchases": {"select": select(_p.customer_hash, _p.article_id, _p.t_dat, _p.label_arrived_at),
                  "time": "t_dat", "label_arrived": "label_arrived_at"},
    "served": {"select": select(_r.customer_hash, _r.served_at, _r.articles).where(_r.traffic == bindparam("traffic")),
               "time": "served_at"},
}


def articles_sold(window):
    """One entry per item sold: raw purchases as they are, aggregated sales (article_id, n) expanded."""
    if "n" in window:
        return window["article_id"].repeat(window["n"]).reset_index(drop=True)
    return window["article_id"]


def top_articles(article_ids, k):
    """The k most bought articles; equal counts -> smaller article_id first (the recommender's tie rule)."""
    counts = pd.Series(article_ids).value_counts().rename_axis("article_id").reset_index(name="count")
    counts = counts.sort_values(["count", "article_id"], ascending=[False, True])
    return counts["article_id"].head(k).to_list()


def week_profile(article_ids):
    """The profile of the week a table was built on: its top 100, its popularity list, its 1,000 most sold articles."""
    article_ids = pd.Series(article_ids)
    top1000 = [str(a) for a in article_ids.value_counts().nlargest(1000).index]
    return {"top100": [str(a) for a in top_articles(article_ids, 100)],
            "pop30": [str(a) for a in top_articles(article_ids, FILLER)],
            "features": {"article_id": {"kind": "js", "cats": top1000,
                                        "counts": bin_counts_categorical(article_ids, top1000)}}}


@register
class RecsysAdapter:
    name = "recsys"

    def __init__(self, source, label_source, profile_dir, lift_column="lift_frozen",
                 profile_file="recsys_week_profile.json", rolling=False):
        """label_source: the notebooks' weekly lift table, or None = compute lift from the log (served + purchases).
        rolling: the lists are rebuilt every week, so the training week is the week before each window (Day 8
        refreshed); otherwise profile_file is the week the served table was built on."""
        self.source = source                    # sales (and, on Neon, purchases + the served log)
        self.label_source = label_source
        self.profile_dir = Path(profile_dir)
        self.lift_column = lift_column
        self.profile_file = profile_file
        self.rolling = rolling
        self.start = None
        self._profiles = {}

    @property
    def model_hash(self):
        """The served table this profile was built for (None when rolling: rebuilt from the log every week)."""
        if self.rolling:
            return None
        return load_profile(self.profile_dir / self.profile_file).get("model_hash")

    def load_window(self, start, end):
        self.start = start
        return self.source.read("transactions", start, end)

    def window_size(self, window):
        """Items sold: the aggregated feed has one row per article, so len(window) would undercount."""
        return len(articles_sold(window))

    def load_labels(self, start, end, as_of=None):
        if self.label_source is None:
            return self.lift_from_log(start, end, as_of)
        lifts = self.label_source.read("frozen_week_scores_day8")
        week = lifts[pd.to_datetime(lifts["first_day"]) == start]
        return None if week.empty else week

    def lift_from_log(self, start, end, as_of):
        """Lift = recall@10 of the lists served this week / recall@10 of last week's popularity, same buyers.
        Only purchases that had arrived by as_of."""
        bought = self.source.read("purchases", start, end, as_of)
        served = self.source.read("served", start, end)
        if bought.empty or served.empty:
            return None
        popular = set(top_articles(articles_sold(self.source.read("transactions", start - WEEK, start)), K))
        lists = served.sort_values("served_at").groupby("customer_hash")["articles"].last()  # what they last saw
        bought = bought.groupby("customer_hash")["article_id"].agg(set)
        buyers = bought.index.intersection(lists.index)
        recall_lists = np.mean([len(set(lists[c][:K]) & bought[c]) / len(bought[c]) for c in buyers])
        recall_popular = np.mean([len(popular & bought[c]) / len(bought[c]) for c in buyers])
        return pd.DataFrame({self.lift_column: [recall_lists / recall_popular], "buyers": [len(buyers)]})

    def profiles(self):
        key = self.start if self.rolling else "fixed"
        if key not in self._profiles:
            if self.rolling:
                week = articles_sold(self.source.read("transactions", self.start - WEEK, self.start))
                profile = {"source": {"rows": len(week)}, **week_profile(week)}
            else:
                profile = load_profile(self.profile_dir / self.profile_file)
            self._profiles[key] = {"training_week": profile}
        return self._profiles[key]

    def custom_signal(self, sig, window):
        p = self.profiles()["training_week"]
        if sig["layer"] != "label" and not p["top100"]:
            return {"value": None}               # no sales in the training week (before the feed began): not judged
        if sig["name"] == "pop_js":
            sales = p["features"]["article_id"]
            return score_from_counts(sales["counts"], window_counts(articles_sold(window), sales), "js")
        if sig["name"] == "top100_overlap":
            this_week = {str(a) for a in top_articles(articles_sold(window), 100)}
            return len(this_week & set(p["top100"])) / 100
        if sig["name"] == "dead_pop30":
            sold = set(window["article_id"].astype(str))
            dead = 1 - np.mean([a in sold for a in p["pop30"]])
            return round(dead, 9)                # 1 - 29/30 is a hair below 1/30 in floating point
        if sig["name"] == "lift_over_popularity":
            row = window.iloc[0]
            return {"value": row[self.lift_column], "events": int(row["buyers"])}
        return None
