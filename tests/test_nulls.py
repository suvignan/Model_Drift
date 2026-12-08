import numpy as np
import pandas as pd
import pytest

from drift.metrics.nulls import block_null, luck_formula, random_row_null
from drift.metrics.psi import score_from_counts
from drift.profiles.profile import bin_counts_numeric, bucket_ids, make_profile
from tests.conftest import FIX


@pytest.fixture
def amt():
    return pd.read_parquet(FIX / "fraud/predictions.parquet")["amt"]       # 1,000 fixture rows


def test_random_row_null_mean_is_within_15_percent_of_the_formula(amt):
    profile = make_profile(amt, "psi")
    ids = bucket_ids(amt, profile)
    n = 200
    scores = random_row_null(ids, profile["counts"], n, "psi", n_draws=400, seed=0)
    formula = luck_formula(1, 10, n, len(amt) - n)                     # c = 1: the mean, not the q99
    assert abs(scores.mean() / formula - 1) < 0.15


def test_js_luck_is_the_square_root_form():
    assert luck_formula(1, 2, 100, 100, form="js") == pytest.approx(np.sqrt(luck_formula(1, 2, 100, 100)))


def test_block_null_equals_scoring_the_block_against_the_rest(amt):
    profile = make_profile(amt, "psi")
    ids = bucket_ids(amt, profile)
    mask = np.zeros(len(amt), bool)
    mask[:300] = True
    block = bin_counts_numeric(amt[mask], profile["edges"])
    rest = bin_counts_numeric(amt[~mask], profile["edges"])
    assert block_null(ids, profile["counts"], mask, "psi") == pytest.approx(score_from_counts(rest, block, "psi"),
                                                                            abs=1e-12)
