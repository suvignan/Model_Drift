import numpy as np
import pytest

from drift.metrics.psi import psi, psi_from_props, score_from_counts


def test_paper_example_is_0_0629():
    total, _ = psi_from_props([0.50, 0.30, 0.20], [0.40, 0.30, 0.30], eps=1e-4)
    assert total == pytest.approx(0.0629, abs=5e-5)


def test_swapping_reference_and_current_gives_the_same_value():
    a, _ = psi_from_props([0.50, 0.30, 0.20], [0.40, 0.30, 0.30], eps=1e-4)
    b, _ = psi_from_props([0.40, 0.30, 0.30], [0.50, 0.30, 0.20], eps=1e-4)
    assert a == pytest.approx(b, abs=1e-15)


def test_identical_samples_give_zero():
    values = np.random.default_rng(0).normal(size=1000)
    total, _ = psi(values, values)
    assert total == 0


def test_empty_bin_with_eps_1e4_contributes_0_690():
    _, contribution = psi_from_props([0.10, 0.90], [0.0, 1.0], eps=1e-4)
    assert contribution[0] == pytest.approx(0.690, abs=5e-4)


def test_counts_path_equals_raw_psi():
    rng = np.random.default_rng(1)
    ref, cur = rng.normal(size=2000), rng.normal(0.3, 1, size=500)
    raw, table = psi(ref, cur)
    from_counts = score_from_counts(table["Reference_Count"].to_numpy(), table["Current_Count"].to_numpy(), "psi")
    assert from_counts == pytest.approx(raw, abs=1e-12)
