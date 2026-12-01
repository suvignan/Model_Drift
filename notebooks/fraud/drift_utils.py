"""Drift scores shared by every fraud notebook (Day 4 onwards).

Moved here from 02_psi.ipynb and 03_tests.ipynb so they are written once.
Fixed choices for the whole project: 10 bins, eps = 0.0001.
"""
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency

# Which score each feature uses (Day 3, subtask 7)
FEATURE_KIND = {
    "amt": "psi",
    "age": "psi",
    "secs_since_last": "psi",
    "card_avg_amt_before": "psi",
    "amt_ratio": "psi",
    "hour": "psi",
    "txn_count_24h": "psi",
    "category": "js",
    "is_first_txn": "js",
}


# ---------- Day 2: PSI ----------

def psi_from_props(ref_p, cur_p, eps):
    """PSI from two lists of proportions (same bins, same order)."""
    ref_p = np.array(ref_p)
    cur_p = np.array(cur_p)
    ref_p = np.maximum(ref_p, eps)
    cur_p = np.maximum(cur_p, eps)
    contribution = (cur_p - ref_p) * np.log(cur_p / ref_p)
    total = np.sum(contribution)
    return total, contribution


def psi(ref, cur, bins=10, eps=0.0001):
    """PSI from raw values: reference-quantile bins + a NaN bin. Returns the total and a per-bin table."""
    # 1. Convert ref and cur into numpy arrays of floats
    ref = np.array(ref, dtype=float)
    cur = np.array(cur, dtype=float)

    # 2. Separate NaN values from real values
    ref_valid = ref[~np.isnan(ref)]
    cur_valid = cur[~np.isnan(cur)]
    ref_nan = np.isnan(ref).sum()
    cur_nan = np.isnan(cur).sum()

    # 3. Bin edges from REFERENCE quantiles only
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.quantile(ref_valid, quantiles)

    # 4. Remove repeated edges
    edges = np.unique(edges)

    # 5. First and last edges open to infinity
    edges[0] = -np.inf
    edges[-1] = np.inf

    # 6. Count values per bin
    ref_counts, _ = np.histogram(ref_valid, bins=edges)
    cur_counts, _ = np.histogram(cur_valid, bins=edges)

    # 7. NaN counts as an extra bin
    ref_counts = np.append(ref_counts, ref_nan)
    cur_counts = np.append(cur_counts, cur_nan)

    # 8. Counts -> proportions
    ref_props = ref_counts / len(ref)
    cur_props = cur_counts / len(cur)

    # 9. PSI
    total, contribution = psi_from_props(ref_props, cur_props, eps)

    # 10. Per-bin table, with a label showing each bin's range
    bin_labels = []
    for k in range(len(edges) - 1):
        bin_labels.append(f"{edges[k]:.4g} to {edges[k+1]:.4g}")   # 4 significant digits, so tiny scores stay readable
    bin_labels.append("NaN")

    table = pd.DataFrame({
        "bin": bin_labels,
        "Reference_Count": ref_counts,
        "Current_Count": cur_counts,
        "Reference_Proportion": ref_props,
        "Current_Proportion": cur_props,
        "PSI_Contribution": contribution,
    })
    return total, table


# ---------- Day 3: KS, chi-square, JS ----------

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


# ---------- Day 4: prepare the reference ONCE, then score many windows fast ----------

def bin_counts_numeric(values, edges):
    """Counts per bin for any window, using the reference's edges. The last bin = NaN count."""
    values = np.array(values, dtype=float)
    is_nan = np.isnan(values)
    counts, _ = np.histogram(values[~is_nan], bins=edges)
    return np.append(counts, is_nan.sum())


def ref_profile_numeric(ref_values, bins=10):
    """Run once per numeric feature: the reference's bin edges and its counts per bin (incl. NaN bin)."""
    values = np.array(ref_values, dtype=float)
    clean = values[~np.isnan(values)]

    # 1. Edges from reference quantiles (the same as psi())
    edges = np.quantile(clean, np.linspace(0, 1, bins + 1))
    # 2. Remove repeated edges, then open both ends
    edges = np.unique(edges)
    edges[0] = -np.inf
    edges[-1] = np.inf
    # 3-4. Counts per bin + NaN bin. Keep COUNTS (not proportions): the null subtracts them.
    counts = bin_counts_numeric(values, edges)
    return {"kind": "psi", "edges": edges, "counts": counts}


def bin_counts_categorical(values, cats):
    """Counts per reference category, plus one last 'other' bucket for categories the reference never had."""
    values = pd.Series(np.asarray(values)).astype(str)
    counts = values.value_counts().reindex(cats, fill_value=0).values
    other = len(values) - counts.sum()
    return np.append(counts, other)


def ref_profile_categorical(ref_values):
    """Run once per categorical/binary feature: the category list (fixed from the reference) and its counts."""
    cats = sorted(pd.Series(np.asarray(ref_values)).astype(str).unique())
    counts = bin_counts_categorical(ref_values, cats)
    return {"kind": "js", "cats": cats, "counts": counts}


def make_profile(ref_values, kind):
    """The right reference profile for this feature's kind."""
    if kind == "psi":
        return ref_profile_numeric(ref_values)
    return ref_profile_categorical(ref_values)


def window_counts(values, profile):
    """Counts for any window, in the same layout as the profile."""
    if profile["kind"] == "psi":
        return bin_counts_numeric(values, profile["edges"])
    return bin_counts_categorical(values, profile["cats"])


def bucket_ids(values, profile):
    """Which bucket (bin, category, NaN or 'other') each row falls in, as a whole number.

    Computed once for the reference; then any sample's counts are just
    np.bincount(ids[sample_rows], minlength=number_of_buckets), which is very fast.
    """
    n_buckets = len(profile["counts"])
    if profile["kind"] == "psi":
        values = np.array(values, dtype=float)
        # the same rule as np.histogram: bin k holds edges[k] <= x < edges[k+1]
        ids = np.searchsorted(profile["edges"], values, side="right") - 1
        ids[np.isnan(values)] = n_buckets - 1          # the NaN bucket is last
    else:
        values = pd.Series(np.asarray(values)).astype(str)
        ids = pd.Categorical(values, categories=profile["cats"]).codes.astype(np.int64)
        ids[ids == -1] = n_buckets - 1                 # unseen category -> 'other' bucket (last)
    return ids


def score_from_counts(ref_counts, cur_counts, kind, eps=1e-4):
    """Counts -> proportions -> PSI (numeric) or JS distance (categorical/binary)."""
    ref_p = ref_counts / ref_counts.sum()
    cur_p = cur_counts / cur_counts.sum()
    if kind == "psi":
        total, _ = psi_from_props(ref_p, cur_p, eps)
        return total
    return jensenshannon(ref_p, cur_p, base=2)
