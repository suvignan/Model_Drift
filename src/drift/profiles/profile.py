"""Reference profiles: bin edges + counts, built once, saved as small JSON files the job reads."""
import copy
import json

import numpy as np
import pandas as pd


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


# ---------- Day 10: save / load as JSON ----------
# In memory: {"kind": "psi", "edges": [-inf, ..., inf], "counts": [..., nan]}
#            {"kind": "js",  "cats": [...],             "counts": [..., other]}
# On disk:   numeric:     inner_edges (no infinities: not valid JSON), counts, nan_count
#            categorical: categories, counts, other_count

def save_profile(profile, path):
    """Write a profile {"service", ..., "features": {name: feature profile}} as plain JSON."""
    out = copy.deepcopy(profile)
    for name, f in out["features"].items():
        counts = [int(c) for c in f.pop("counts")]       # numpy ints aren't JSON
        if f["kind"] == "psi":
            edges = f.pop("edges")
            out["features"][name] = {
                "kind": "numeric",
                "inner_edges": [float(x) for x in edges[1:-1]],
                "counts": counts[:-1],
                "nan_count": counts[-1],
            }
        else:
            out["features"][name] = {
                "kind": "categorical",
                "categories": [str(c) for c in f.pop("cats")],
                "counts": counts[:-1],
                "other_count": counts[-1],
            }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, allow_nan=False)    # allow_nan=False: a NaN or inf fails loudly


def load_profile(path):
    """Read a profile file back into the in-memory layout (edges with -inf/+inf, counts as arrays)."""
    with open(path, encoding="utf-8") as fh:
        p = json.load(fh)
    for name, f in p["features"].items():
        if f["kind"] == "numeric":
            p["features"][name] = {
                "kind": "psi",
                "edges": np.array([-np.inf, *f["inner_edges"], np.inf]),
                "counts": np.array(f["counts"] + [f["nan_count"]]),
            }
        else:
            p["features"][name] = {
                "kind": "js",
                "cats": f["categories"],
                "counts": np.array(f["counts"] + [f["other_count"]]),
            }
    return p
