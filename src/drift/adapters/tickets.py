"""Tickets: the router's prediction log (team, confidence, text length, XXXX flag); no ticket text."""
from pathlib import Path

import pandas as pd

from drift.adapters.base import register
from drift.metrics.performance import pooled_macro_f1
from drift.metrics.psi import score_from_counts
from drift.profiles.profile import load_profile, make_profile, window_counts

LOG = "router_preds_day9"
REVIEW_THRESH = 0.6            # router params.yaml serving.thresholds.lr


@register
class TicketsAdapter:
    name = "tickets"

    def __init__(self, source, profile_dir, contracts=(), reference_months=2, pool_months=6):
        self.source = source
        self.profile_dir = Path(profile_dir)
        self.contract_rules = list(contracts)
        self.reference_months = reference_months      # decision 11: the 2 months before the window
        self.pool_months = pool_months                # decision 17: a small class may pool up to 6 months
        self.start = None
        self._profiles = {}                           # one set per window start

    def load_window(self, start, end):
        self.start = start                            # the rolling reference depends on it
        return self.source.read(LOG, start, end)

    def load_labels(self, start, end):
        # The months a small class may need, up to the window's end
        earliest = start - pd.DateOffset(months=self.pool_months - 1)
        labels = self.source.read(LOG, earliest, end)
        return labels[labels["label"].notna()]

    def profiles(self):
        """Rolling: rebuilt from the log for every window (the 2 months before it). Train: a fixed file."""
        if self.start in self._profiles:
            return self._profiles[self.start]
        earliest = self.start - pd.DateOffset(months=self.reference_months)
        ref = self.source.read(LOG, earliest, self.start)
        recent = {
            "source": {"rows": len(ref)},
            "review_rate": (ref["conf"] < REVIEW_THRESH).mean(),
            "features": {
                "team_mix_pred": make_profile(ref["pred"], "js"),
                "conf": make_profile(ref["conf"], "psi"),
                "text_len": make_profile(ref["text_len"], "psi"),
            },
        }
        self._profiles[self.start] = {"recent": recent, "train": load_profile(self.profile_dir / "tickets_train.json")}
        return self._profiles[self.start]

    def custom_signal(self, sig, window):
        p = self.profiles()
        if sig["name"] == "team_mix_pred":
            mix = p["recent"]["features"]["team_mix_pred"]
            return score_from_counts(mix["counts"], window_counts(window["pred"], mix), "js")
        if sig["name"] == "team_mix_vs_train":
            mix = p["train"]["features"]["team_mix_pred"]
            return score_from_counts(mix["counts"], window_counts(window["pred"], mix), "js")
        if sig["name"] == "review_rate_change":
            return (window["conf"] < REVIEW_THRESH).mean() / p["recent"]["review_rate"] - 1
        if sig["name"] == "macro_f1":
            month = self.start.strftime("%Y-%m")
            f1, lo, hi, _ = pooled_macro_f1(window["label"], window["pred"], window["month"], month,
                                            min_labels=sig["pooling"]["min_labels_per_class"],
                                            max_periods=sig["pooling"]["max_months"])
            return {"value": f1, "hi": hi, "events": int((window["month"] == month).sum()),
                    "amber_floor": sig["amber_floor"], "red_floor": sig["red_floor"]}
        return None

    def contracts(self, window):
        # ponytail: only the XXXX contract can be checked from today's log; the text-length ones need Day 11's n_chars
        for rule in self.contract_rules:
            if rule["rule"] == "contains_share" and window["has_xxxx"].mean() < rule["min_share"]:
                return False
        return True
