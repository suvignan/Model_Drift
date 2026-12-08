"""Recsys: a week of purchases vs the week the served lists were built on; lift arrives a week later."""
from pathlib import Path

import numpy as np
import pandas as pd

from drift.adapters.base import register
from drift.metrics.psi import score_from_counts
from drift.profiles.profile import load_profile, window_counts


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


@register
class RecsysAdapter:
    name = "recsys"

    def __init__(self, source, label_source, profile_dir, lift_column="lift_frozen"):
        self.source = source                    # purchases
        self.label_source = label_source        # the weekly lift table
        self.profile_dir = Path(profile_dir)
        self.lift_column = lift_column
        self._profiles = None

    def load_window(self, start, end):
        return self.source.read("transactions", start, end)

    def load_labels(self, start, end, as_of=None):
        lifts = self.label_source.read("frozen_week_scores_day8")
        week = lifts[pd.to_datetime(lifts["first_day"]) == start]
        return None if week.empty else week

    def profiles(self):
        if self._profiles is None:
            self._profiles = {"training_week": load_profile(self.profile_dir / "recsys_week_profile.json")}
        return self._profiles

    def custom_signal(self, sig, window):
        p = self.profiles()["training_week"]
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
