"""KS, chi-square + Cramér's V, and Jensen-Shannon distance on raw values."""
import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency


def ks_stat(a, b):
    """KS D: the largest gap between the two ECDFs (NaN dropped)."""
    a = np.array(a, dtype=float)
    a = a[~np.isnan(a)]
    b = np.array(b, dtype=float)
    b = b[~np.isnan(b)]
    a_sorted = np.sort(a)
    b_sorted = np.sort(b)
    points = np.concatenate([a_sorted, b_sorted])
    cdf_a = np.searchsorted(a_sorted, points, side="right") / len(a_sorted)
    cdf_b = np.searchsorted(b_sorted, points, side="right") / len(b_sorted)
    gap = np.abs(cdf_a - cdf_b)
    return np.max(gap)


def chi2_drift(ref_series, cur_series):
    """Chi-square test + Cramér's V for a categorical feature."""
    cats = sorted(set(ref_series) | set(cur_series))
    r = ref_series.value_counts().reindex(cats, fill_value=0)
    c = cur_series.value_counts().reindex(cats, fill_value=0)
    table = np.vstack([r.values, c.values])
    stat, p, dof, expected = chi2_contingency(table)
    n = table.sum()
    v = np.sqrt(stat / (n * (min(table.shape) - 1)))
    return {"chi2": stat, "p": p, "cramers_v": v}


def js_drift(ref_series, cur_series):
    """Jensen-Shannon distance (base 2, between 0 and 1) for a categorical feature."""
    cats = sorted(set(ref_series) | set(cur_series))
    r = ref_series.value_counts().reindex(cats, fill_value=0)
    c = cur_series.value_counts().reindex(cats, fill_value=0)
    p = r / r.sum()
    q = c / c.sum()
    return jensenshannon(p.values, q.values, base=2)
