"""Point-in-time correctness: the job never uses a label that had not arrived when it ran."""
import copy

import pandas as pd

from drift.adapters import ParquetSource
from drift.components.evaluate import evaluate_window
from tests.conftest import JAN_2021, fraud_adapter

ARRIVED = pd.Timestamp("2021-03-02 10:00:00", tz="UTC")


def label_source():
    labels = pd.DataFrame({"event_time": [pd.Timestamp("2021-01-01 10:00:00")], "is_fraud": [1],
                           "label_arrived_at": [ARRIVED]})
    return ParquetSource(time_cols={"labels": "event_time"}, label_cols={"labels": "label_arrived_at"},
                         frames={"labels": labels})


def test_label_arriving_one_second_after_as_of_is_not_returned():
    source = label_source()
    start, end = JAN_2021
    assert len(source.read("labels", start, end, as_of=ARRIVED - pd.Timedelta(seconds=1))) == 0
    assert len(source.read("labels", start, end, as_of=ARRIVED)) == 1


def test_naive_as_of_is_read_as_utc():
    assert len(label_source().read("labels", *JAN_2021, as_of=pd.Timestamp("2021-03-02 10:00:00"))) == 1


def recall_level(spec, as_of):
    results = evaluate_window(fraud_adapter("fraud", spec), spec, *JAN_2021, as_of=as_of)
    return {r["signal"]: r for r in results}["recall"]


def test_job_at_window_end_has_no_labels_yet_so_insufficient_not_green(fraud_spec):
    spec = copy.deepcopy(fraud_spec)
    for sig in spec["signals"]:
        if sig["name"] == "recall":
            sig["min_events"] = 5                      # the fixture window has ~20 frauds
    assert recall_level(spec, as_of=None)["level"] == "insufficient data"          # as_of = window end
    late = recall_level(spec, as_of=JAN_2021[1] + pd.Timedelta(days=61))          # all 60-day labels in
    assert late["level"] != "insufficient data" and late["value"] is not None


def test_labels_trickle_in_between(fraud_spec):
    adapter = fraud_adapter("fraud", fraud_spec)
    start, end = JAN_2021
    half = adapter.load_labels(start, end, as_of=start + pd.Timedelta(days=74))   # Jan 1-15 arrived, rest not
    full = adapter.load_labels(start, end, as_of=end + pd.Timedelta(days=60))
    assert 0 < len(half) < len(full)
    assert half["label_arrived_at"].max() <= (start + pd.Timedelta(days=74)).tz_localize("UTC")
