from drift.components.evaluate import evaluate_window, summarize
from tests.conftest import JAN_2021, fraud_adapter


def test_small_window_signals_are_insufficient_with_the_reason(fraud_spec):
    fraud_spec["windows"]["min_rows"] = 20_000                     # the fixture month has 1,000 rows
    results = evaluate_window(fraud_adapter("fraud", fraud_spec), fraud_spec, *JAN_2021)
    amt = next(r for r in results if r["signal"] == "amt")
    assert amt["level"] == "insufficient data"
    assert amt["reason"] == "n=1,000 < min_rows=20,000"


def test_insufficient_never_green(fraud_spec):
    fraud_spec["windows"]["min_rows"] = 20_000
    level, reasons = summarize(fraud_spec, evaluate_window(fraud_adapter("fraud", fraud_spec), fraud_spec, *JAN_2021))
    assert level == "insufficient data"
    assert reasons.startswith("n=1,000 < min_rows=20,000")


def test_green_labels_cannot_make_an_unjudged_window_green():
    from drift.metrics.thresholds import window_verdict
    spec = {"window_rule": {"red": {"top_features": [], "min_red_inputs": 1, "red_layers": ["label"]}},
            "signals": [{"name": "conf", "layer": "score", "alert": True},
                        {"name": "macro_f1", "layer": "label", "alert": True}]}
    level, _ = window_verdict(spec, {"conf": ("insufficient data", "n=1,690 < min_rows=2,000"),
                                     "macro_f1": ("green", None)}, contracts_ok=True)
    assert level == "insufficient data"
