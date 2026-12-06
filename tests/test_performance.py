import numpy as np
import pytest

from drift.metrics.performance import pooled_macro_f1


def make_log():
    """Big class 'a' (200 labels a month) and small class 'b' (60 a month), 3 months."""
    labels, preds, periods = [], [], []
    for month in ["m1", "m2", "m3"]:
        labels += ["a"] * 200 + ["b"] * 60
        preds += ["a"] * 200 + ["b"] * 30 + ["a"] * 30           # 'b' half right
        periods += [month] * 260
    return np.array(labels), np.array(preds), np.array(periods)


def test_small_class_is_pooled_not_dropped():
    labels, preds, periods = make_log()
    f1, lo, hi, table = pooled_macro_f1(labels, preds, periods, "m3", min_labels=100)
    table = table.set_index("class")
    assert table.loc["a", "periods"] == 1                      # 200 labels in m3: enough alone
    assert table.loc["b", "periods"] == 2                      # 60 in m3, 120 over m2-m3
    assert table.loc["b", "f1"] == pytest.approx(2 * 60 / (2 * 60 + 60))   # tp 60, fn 60, fp 0
    assert f1 == pytest.approx(table["f1"].mean())
    assert lo <= f1 <= hi


def test_one_period_equals_plain_macro_f1():
    labels, preds, periods = make_log()
    f1, _, _, table = pooled_macro_f1(labels, preds, periods, "m3", min_labels=1)
    assert (table["periods"] == 1).all()
    f1_a = 2 * 200 / (2 * 200 + 30)                            # tp 200, fp 30
    f1_b = 2 * 30 / (2 * 30 + 30)                              # tp 30, fn 30
    assert f1 == pytest.approx((f1_a + f1_b) / 2)
