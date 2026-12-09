"""Tickets: the router's prediction log (team, confidence, text length, XXXX flag); no ticket text."""
from pathlib import Path

import pandas as pd
from sqlalchemy import Double, bindparam, cast, func, select

from drift.adapters.base import as_utc, register
from drift.db import TicketLabel, TicketPrediction
from drift.metrics.performance import pooled_macro_f1
from drift.metrics.psi import score_from_counts
from drift.profiles.profile import load_profile, make_profile, window_counts

REVIEW_THRESH = 0.6            # router params.yaml serving.thresholds.lr
NOT_ROUTED = "(not routed)"
REQUEST_METRICS = ["oov_rate", "n_placeholders", "top2_margin"]

# Logical tables: "log" (one row per routed ticket) and "labels" (true team, with its arrival time).
# NEON_TABLES: the only queries NeonSource may run, as ORM selects. text_len = the model's token count.
_p, _l = TicketPrediction, TicketLabel
_pred = func.coalesce(_p.team, NOT_ROUTED).label("pred")      # no_content / too_short: the model was never called
_month = func.to_char(func.timezone("UTC", _p.created_at), "YYYY-MM").label("month")
NEON_TABLES = {
    "log": {"select": select(_p.created_at.label("event_time"), _month, _pred,
                             _p.confidence.label("conf"), cast(_p.n_tokens, Double).label("text_len"),
                             _p.raw_has_xxxx.label("has_xxxx"), _p.text_len.label("n_chars"), _p.oov_rate,
                             cast(_p.n_placeholders, Double).label("n_placeholders"), _p.top2_margin)
                      .where(_p.traffic == bindparam("traffic"), _p.status == 200),
            "time": "event_time"},
    "labels": {"select": select(_p.created_at.label("event_time"), _month, _l.true_team.label("label"),
                                _pred, _l.label_arrived_at)
                         .join(_l, _l.request_id == _p.request_id)
                         .where(_p.traffic == bindparam("traffic")),
               "time": "event_time", "label_arrived": "label_arrived_at"},
}


@register
class TicketsAdapter:
    name = "tickets"

    def __init__(self, source, profile_dir, contracts=(), reference_months=2, pool_months=6, period_days=None):
        self.source = source
        self.profile_dir = Path(profile_dir)
        self.contract_rules = list(contracts)
        self.reference_months = reference_months      # decision 11: the 2 months before the window
        self.pool_months = pool_months                # decision 17: a small class may pool up to 6 months
        self.period_days = period_days                # None = calendar months; 28 = the job's rolling windows
        self.end = None
        self.start = None
        self._profiles = {}                           # one set per window start

    @property
    def model_hash(self):
        """The router model the train profile was built for (its /version model_sha256)."""
        return load_profile(self.profile_dir / "tickets_train.json").get("model_hash")

    def load_window(self, start, end):
        self.start = start                            # the rolling reference depends on it
        self.end = end
        return self.source.read("log", start, end)

    def load_labels(self, start, end, as_of=None):
        # The months a small class may need, up to the window's end; only labels that had arrived by as_of
        earliest = start - pd.DateOffset(months=self.pool_months - 1)
        labels = self.source.read("labels", earliest, end, as_of)
        labels = labels[labels["label"].notna()]
        return labels if len(labels) else None

    def profiles(self):
        """Rolling: rebuilt from the log for every window (the 2 months before it). Train: a fixed file."""
        if self.start in self._profiles:
            return self._profiles[self.start]
        earliest = self.start - pd.DateOffset(months=self.reference_months)
        ref = self.source.read("log", earliest, self.start)
        recent = {
            "source": {"rows": len(ref)},
            "review_rate": (ref["conf"] < REVIEW_THRESH).mean(),
            "features": {},
        }
        columns = [("team_mix_pred", "pred", "js"), ("conf", "conf", "psi"), ("text_len", "text_len", "psi")]
        for name, column, kind in columns + [(m, m, "psi") for m in REQUEST_METRICS]:
            if column in ref and ref[column].notna().any():   # no reference yet (new service, metrics logged
                recent["features"][name] = make_profile(ref[column], kind)  # only since Day 11): not judged
        self._profiles[self.start] = {"recent": recent, "train": load_profile(self.profile_dir / "tickets_train.json")}
        return self._profiles[self.start]

    def custom_signal(self, sig, window):
        p = self.profiles()
        if sig["name"] == "team_mix_pred":
            mix = p["recent"]["features"].get("team_mix_pred")
            if mix is None:
                return {"value": None}                # no reference rows -> insufficient data (not vs train!)
            return {"value": score_from_counts(mix["counts"], window_counts(window["pred"], mix), "js"),
                    "n_ref": p["recent"]["source"]["rows"]}         # n_ref: the luck part needs it
        if sig["name"] == "team_mix_vs_train":
            mix = p["train"]["features"]["team_mix_pred"]
            return score_from_counts(mix["counts"], window_counts(window["pred"], mix), "js")
        if sig["name"] == "review_rate_change":
            return (window["conf"] < REVIEW_THRESH).mean() / p["recent"]["review_rate"] - 1
        if sig["name"] == "macro_f1":
            if self.period_days:                      # blocks of period_days ending at the window's end: -1 = this one
                block = pd.Timedelta(days=self.period_days)
                periods = ((pd.to_datetime(window["event_time"], utc=True) - as_utc(self.end)) // block).to_numpy()
                current = -1
            else:
                periods = window["month"].to_numpy()
                current = self.start.strftime("%Y-%m")
            f1, lo, hi, _ = pooled_macro_f1(window["label"], window["pred"], periods, current,
                                            min_labels=sig["pooling"]["min_labels_per_class"],
                                            max_periods=sig["pooling"]["max_months"])
            return {"value": f1, "hi": hi, "events": int((periods == current).sum()),
                    "amber_floor": sig["amber_floor"], "red_floor": sig["red_floor"]}
        return None

    def contracts(self, window):
        """Every contract whose column is in the log must hold. 'narrative' itself is never logged (privacy),
        so its not-empty rule is the API's own job (it answers no_content), not the drift job's."""
        for rule in self.contract_rules:
            column = rule.get("column", rule["field"])
            if column not in window:
                continue
            if rule["rule"] == "contains_share" and window[column].mean() < rule["min_share"]:
                return False
            if rule["rule"] == "max" and window[column].max() > rule["max"]:
                return False
        return True
