import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp

from drift.metrics.distances import js_drift, ks_stat
from drift.metrics.psi import score_from_counts
from drift.profiles.profile import make_profile, window_counts


def test_ks_paper_example_is_0_4():
    assert ks_stat([1, 2, 3, 4, 5], [3, 4, 5, 6, 7]) == pytest.approx(0.4)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ks_matches_scipy(seed):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=300), rng.normal(0.2, 1.1, size=200)
    assert ks_stat(a, b) == pytest.approx(ks_2samp(a, b).statistic, abs=1e-12)


def test_js_identical_is_0_and_disjoint_is_1():
    same = pd.Series(["a", "b", "b", "c"])
    assert js_drift(same, same) == pytest.approx(0, abs=1e-12)
    assert js_drift(pd.Series(["a", "a"]), pd.Series(["b", "b"])) == pytest.approx(1)


def test_new_category_goes_to_other():
    profile = make_profile(pd.Series(["a", "b", "b"]), "js")
    counts = window_counts(pd.Series(["a", "new", "new"]), profile)
    assert list(counts) == [1, 0, 2]                    # a, b, other


def test_merging_unseen_categories_into_other_keeps_js_exact():
    ref = pd.Series(["a"] * 50 + ["b"] * 50)
    cur = pd.Series(["a"] * 40 + ["b"] * 40 + ["x"] * 10 + ["y"] * 10)
    profile = make_profile(ref, "js")
    from_profile = score_from_counts(profile["counts"], window_counts(cur, profile), "js")
    assert from_profile == pytest.approx(js_drift(ref, cur), abs=1e-12)
