"""PSI (numeric features) and the counts -> score step shared by PSI and JS. Fixed: 10 bins, eps = 0.0001."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon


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


def score_from_counts(ref_counts, cur_counts, kind, eps=1e-4):
    """Counts -> proportions -> PSI (numeric) or JS distance (categorical/binary)."""
    ref_p = ref_counts / ref_counts.sum()
    cur_p = cur_counts / cur_counts.sum()
    if kind == "psi":
        total, _ = psi_from_props(ref_p, cur_p, eps)
        return total
    return jensenshannon(ref_p, cur_p, base=2)
