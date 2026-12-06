"""The 4 Day 9 checks, with the real spec entries, plus the rules around them."""
from pathlib import Path

import pytest

from drift.metrics.nulls import luck_formula
from drift.metrics.thresholds import apply_persistence, level, seasonal_downgrade, thresholds_for
from drift.spec.loader import load_spec

CONFIG = Path(__file__).resolve().parents[1] / "config"
N_REF = 1_070_966
FRAUD = {sig["name"]: sig for sig in load_spec(CONFIG / "monitoring_spec_fraud.yaml")["signals"]}
RECSYS = {sig["name"]: sig for sig in load_spec(CONFIG / "monitoring_spec_recsys.yaml")["signals"]}


def test_amt_at_70k_rows_is_set_by_materiality_not_luck():
    amber, red = thresholds_for(FRAUD["amt"], n=70_000, n_ref=N_REF)
    assert amber == FRAUD["amt"]["materiality"]
    assert luck_formula(2.28, 10, 70_000, N_REF) < 0.001


def test_smaller_window_gets_a_bigger_luck_line():
    assert luck_formula(2.28, 10, 30_000, N_REF) > luck_formula(2.28, 10, 70_000, N_REF)


def test_seasonal_downgrade_turns_red_into_amber_with_a_reason():
    sig = FRAUD["txn_count_24h"]
    amber, red = thresholds_for(sig, n=139_538, n_ref=N_REF)
    plain = level(0.5802, amber, red)                     # Day 3: December 2020 txn_count_24h
    assert plain == "red"
    assert seasonal_downgrade(plain, 0.0005, sig) == ("amber", "seasonal")   # Dec 2020 vs Dec 2019
    assert seasonal_downgrade(plain, 0.9, sig) == ("red", None)              # not like last year: stays red


def test_direction_low_overlap():
    amber, red = thresholds_for(RECSYS["top100_overlap"], n=1, n_ref=1)
    assert level(0.05, amber, red, "low") == "red"
    assert level(0.30, amber, red, "low") == "amber"
    assert level(0.60, amber, red, "low") == "green"


def test_signal_without_any_threshold_source_fails_loudly():
    with pytest.raises(ValueError):
        thresholds_for({"name": "x", "direction": "high"}, n=10, n_ref=10)


def test_amber_after_amber_or_red_becomes_red():
    spec = {"signals": [{"name": "f1", "amber_in_a_row_for_red": 2}]}
    assert apply_persistence(spec, {"f1": ("amber", None)}, {"f1": "amber"})["f1"][0] == "red"
    assert apply_persistence(spec, {"f1": ("amber", None)}, {"f1": "red"})["f1"][0] == "red"
    assert apply_persistence(spec, {"f1": ("amber", None)}, {"f1": "green"})["f1"][0] == "amber"


def test_same_week_last_year_was_unusual_turns_red_into_amber():
    sig = RECSYS["top100_overlap"]                         # low is bad; last year's own q05 = 0.37
    assert seasonal_downgrade("red", 0.32, sig) == ("amber", "seasonal")   # 2019 summer sale week
    assert seasonal_downgrade("red", 0.60, sig) == ("red", None)           # a normal week last year
    assert seasonal_downgrade("amber", 0.32, sig) == ("amber", None)       # only red is ever downgraded
