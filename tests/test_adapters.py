import pandas as pd

from drift.adapters import ADAPTERS, register
from drift.components.evaluate import evaluate_window, summarize
from drift.profiles.profile import make_profile
from tests.conftest import JAN_2021, fraud_adapter


def by_signal(results):
    return {r["signal"]: r for r in results}


def test_fixture_window_without_drift_is_green(fraud_spec):
    results = evaluate_window(fraud_adapter("fraud", fraud_spec), fraud_spec, *JAN_2021)
    assert by_signal(results)["amt"]["level"] == "green"


def test_amt_times_1_3_is_red_end_to_end(fraud_spec):
    results = evaluate_window(fraud_adapter("fraud_shift", fraud_spec), fraud_spec, *JAN_2021)
    level, reasons = summarize(fraud_spec, results)
    assert by_signal(results)["amt"]["level"] == "red"
    assert level == "red"
    assert "amt red" in reasons


def test_too_few_labels_is_insufficient_not_green(fraud_spec):
    results = evaluate_window(fraud_adapter("fraud", fraud_spec), fraud_spec, *JAN_2021)
    assert by_signal(results)["recall"]["level"] == "insufficient data"


def test_renamed_category_fails_the_contract(fraud_spec):
    adapter = fraud_adapter("fraud", fraud_spec)
    window = adapter.load_window(*JAN_2021)
    window["category"] = window["category"].replace("grocery_pos", "grocery_store")
    assert adapter.contracts(window) is False


def test_tickets_adapter_runs_through_evaluate_window(tickets_adapter):
    adapter, spec = tickets_adapter
    results = evaluate_window(adapter, spec, pd.Timestamp("2025-03-01"), pd.Timestamp("2025-04-01"))
    assert {r["signal"] for r in results} == {"team_mix_pred", "conf", "review_rate_change", "macro_f1", "data_contracts"}
    assert 0 < by_signal(results)["macro_f1"]["value"] < 1


def test_recsys_lift_amber_twice_in_a_row_is_red(recsys_adapter):
    adapter, spec = recsys_adapter
    previous = None
    levels = []
    for start in pd.to_datetime(["2020-05-20", "2020-05-27"]):            # lift 1.9, then 1.8: both amber by value
        results = evaluate_window(adapter, spec, start, start + pd.Timedelta(days=7), previous)
        previous = {r["signal"]: r["level"] for r in results}
        levels.append(by_signal(results)["lift_over_popularity"]["level"])
    assert levels == ["amber", "red"]


def test_new_service_plugs_in_without_changes():
    @register
    class FakeAdapter:
        name = "fake"

        def load_window(self, start, end):
            return pd.DataFrame({"x": [1.0, 2.0, 3.0, 9.0] * 50})

        def load_labels(self, start, end, as_of=None):
            return None

        def profiles(self):
            p = make_profile(pd.Series([1.0, 2.0, 3.0, 4.0] * 50), "psi")
            return {"ref": {"source": {"rows": 200}, "features": {"x": p}}}

        def custom_signal(self, sig, window):
            return None                                   # nothing special: the generic PSI does it

    fake_spec = {"window_rule": {"red": {"top_features": ["x"], "min_red_inputs": 1, "red_layers": []}},
                 "signals": [{"name": "x", "layer": "input", "kind": "psi", "direction": "high", "alert": True,
                              "luck": {"c": 2.0, "bins": 10}}]}
    t0, t1 = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-08")
    res = evaluate_window(ADAPTERS["fake"](), fake_spec, t0, t1)
    assert {r["signal"] for r in res} == {"x"}
    assert res[0]["level"] in {"green", "amber", "red"}
