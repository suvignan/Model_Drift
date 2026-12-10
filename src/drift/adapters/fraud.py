"""Fraud: transactions with their features and the model's score, labels 60 days later."""
from pathlib import Path

import numpy as np
from sqlalchemy import Integer, bindparam, cast, select

from drift.adapters.base import register
from drift.db import FraudPrediction
from drift.metrics.performance import boot_ci
from drift.metrics.psi import score_from_counts
from drift.profiles.profile import bin_counts_numeric, load_profile, window_counts

TIME = "trans_date_trans_time"
FEATURES = ["amt", "category", "hour", "age", "secs_since_last", "is_first_txn", "card_avg_amt_before",
            "amt_ratio", "txn_count_24h"]
INTEGER_FEATURES = {"is_first_txn"}        # categorical: "0"/"1", so it must not come back as 0.0

# The logical tables, and the ONLY queries NeonSource may run for them: ORM selects on the log class,
# with the JSONB inputs unpacked into the same columns the notebook files have.


def _feature(name):
    value = FraudPrediction.features[name]
    if name == "category":
        return value.astext.label(name)
    if name in INTEGER_FEATURES:
        return cast(value.as_float(), Integer).label(name)
    return value.as_float().label(name)


_live_or_replay = FraudPrediction.traffic == bindparam("traffic")
NEON_TABLES = {
    "predictions": {"select": select(FraudPrediction.txn_time.label(TIME), *[_feature(f) for f in FEATURES],
                                     FraudPrediction.score).where(_live_or_replay),
                    "time": TIME},
    "labels": {"select": select(FraudPrediction.txn_time.label(TIME), FraudPrediction.score,
                                FraudPrediction.true_label.label("is_fraud"), FraudPrediction.label_arrived_at)
                         .where(_live_or_replay, FraudPrediction.true_label.is_not(None)),
               "time": TIME, "label_arrived": "label_arrived_at"},
}


def recall(y, alert):
    return (y & alert).sum() / y.sum()


def precision(y, alert):
    return (y & alert).sum() / max(alert.sum(), 1)


@register
class FraudAdapter:
    name = "fraud"

    def __init__(self, source, profile_dir, contracts=(), profiles_for=None):
        self.source = source
        self.profile_dir = Path(profile_dir)
        self.contract_rules = list(contracts)      # the spec's data_contracts
        self.profiles_for = profiles_for           # model hash -> a folder with THAT model's profiles, or None
        self._profiles = None

    def use_model(self, served_hash):
        """Day 13: after a promotion or rollback the service serves another model; its profiles moved with it
        (they live in its registry run). Not found -> keep these profiles, and the preflight says red."""
        if served_hash is None or self.profiles_for is None or str(served_hash)[:12] == (self.model_hash or "")[:12]:
            return
        folder = self.profiles_for(str(served_hash)[:12])
        if folder is not None:
            self.profile_dir, self._profiles = Path(folder), None

    @property
    def model_hash(self):
        """The model the score profile was built for (the API's model_version)."""
        return self.profiles()["val_scores"].get("model_hash")

    def load_window(self, start, end):
        return self.source.read("predictions", start, end)       # the 9 logged inputs + the score

    def load_labels(self, start, end, as_of=None):
        labels = self.source.read("labels", start, end, as_of)  # only labels that had arrived by as_of
        return labels if len(labels) else None

    def profiles(self):
        if self._profiles is None:
            self._profiles = {
                "reference": load_profile(self.profile_dir / "fraud_reference.json"),
                "val_scores": load_profile(self.profile_dir / "fraud_val_scores.json"),
                "seasonal": load_profile(self.profile_dir / "fraud_seasonal.json"),
            }
        return self._profiles

    def last_year_score(self, key, values):
        """The same score vs the same month one year earlier, or None if that month isn't in the profile."""
        feature = self.profiles()["seasonal"]["features"].get(key)
        if feature is None:
            return None
        return score_from_counts(feature["counts"], window_counts(values, feature), feature["kind"])

    def custom_signal(self, sig, window):
        p = self.profiles()
        val_scores = p["val_scores"]
        month = window[TIME].min()
        last_year = f"{month.year - 1}-{month.month:02d}"
        alert = window["score"].to_numpy() >= val_scores["cutoff"]

        if sig["name"] == "score_psi_tail":
            score = val_scores["features"]["score"]
            value = score_from_counts(score["counts"], bin_counts_numeric(window["score"], score["edges"]), "psi")
            return {"value": value, "n_ref": val_scores["source"]["rows"],
                    "last_year": self.last_year_score(f"score_psi_tail@{last_year}", window["score"])}

        if sig["layer"] == "input" and sig.get("seasonal_explainer"):
            feature = p["reference"]["features"][sig["name"]]
            value = score_from_counts(feature["counts"], window_counts(window[sig["name"]], feature), "psi")
            return {"value": value, "n_ref": p["reference"]["source"]["rows"],
                    "last_year": self.last_year_score(f"{sig['name']}@{last_year}", window[sig["name"]])}

        if sig["name"] == "alert_rate_change":
            return alert.mean() / sig["baseline"] - 1

        if sig["layer"] == "label":
            y = window["is_fraud"].to_numpy() == 1
            if y.sum() < sig["min_events"]:
                # too few frauds to judge ("insufficient data"); also: with 0 frauds there is nothing to resample
                return {"value": None, "hi": None, "events": int(y.sum())}
            if sig["name"] == "recall":
                value, lo, hi = boot_ci(y, alert, recall, n_boot=200, seed=42)
                return {"value": value, "hi": hi, "events": int(y.sum()),
                        "amber_floor": sig["amber_floor"], "red_floor": sig["red_floor"]}
            if sig["name"] == "precision_vs_expected":
                # Day 5: the precision the fraud rate alone predicts, with val's TPR and FPR
                fraud_rate = y.mean()
                caught = fraud_rate * val_scores["tpr"]
                expected = caught / (caught + (1 - fraud_rate) * val_scores["fpr"])
                value, lo, hi = boot_ci(y, alert, precision, n_boot=200, seed=42)
                return {"value": value, "hi": hi, "events": int(y.sum()),
                        "amber_floor": expected, "red_floor": expected - 0.15}
        return None

    def contracts(self, window):
        """Every data contract of the spec must hold; checked before any drift maths."""
        for rule in self.contract_rules:
            if rule.get("source") == "health":
                continue                                   # read from the API's /health by the job, not the log
            column = window[rule["field"]]
            if rule["rule"] == "in_set":
                allowed = set(self.profiles()["reference"]["features"][rule["field"]]["cats"])
                if not set(column.astype(str)) <= allowed:
                    return False
            elif rule["rule"] == "range":
                if not column.between(rule["min"], rule["max"]).all():
                    return False
            elif rule["rule"] == "share_above":
                if np.mean(column > rule["threshold"]) > rule["max_share"]:
                    return False
        return True
