import numpy as np
import pandas as pd
import pytest

from drift.metrics.distances import js_drift
from drift.metrics.psi import psi, score_from_counts
from drift.profiles.profile import load_profile, make_profile, save_profile, window_counts
from tests.conftest import FIX


def test_save_load_round_trip(tmp_path):
    values = pd.Series([1.0, 2.0, np.nan, 3.5, 7.0] * 20)
    profile = {"source": {"rows": 100}, "features": {"x": make_profile(values, "psi"),
                                                     "c": make_profile(pd.Series(["a", "b"]), "js")}}
    save_profile(profile, tmp_path / "p.json")
    back = load_profile(tmp_path / "p.json")
    np.testing.assert_array_equal(back["features"]["x"]["edges"], profile["features"]["x"]["edges"])
    np.testing.assert_array_equal(back["features"]["x"]["counts"], profile["features"]["x"]["counts"])
    assert back["features"]["c"]["cats"] == ["a", "b"]
    assert "Infinity" not in (tmp_path / "p.json").read_text()


@pytest.mark.parametrize("feature, kind", [("amt", "psi"), ("secs_since_last", "psi"), ("category", "js")])
def test_profile_score_equals_raw_score(tmp_path, feature, kind):
    reference = pd.read_parquet(FIX / "fraud/predictions.parquet")
    current = pd.read_parquet(FIX / "fraud_shift/predictions.parquet")
    save_profile({"features": {feature: make_profile(reference[feature], kind)}}, tmp_path / "p.json")
    p = load_profile(tmp_path / "p.json")["features"][feature]

    from_profile = score_from_counts(p["counts"], window_counts(current[feature], p), kind)
    if kind == "psi":
        raw, _ = psi(reference[feature], current[feature])
    else:
        raw = js_drift(reference[feature], current[feature])
    assert from_profile == pytest.approx(raw, abs=1e-12)


def test_nan_edge_is_rejected(tmp_path):
    bad = {"features": {"x": {"kind": "psi", "edges": np.array([-np.inf, np.nan, 5.0, np.inf]),
                              "counts": np.array([1, 1, 1, 0])}}}
    with pytest.raises(ValueError):
        save_profile(bad, tmp_path / "bad.json")
