"""Label metrics with a bootstrap range."""
import numpy as np
import pandas as pd


def boot_ci(y, s, metric_fn, n_boot=500, seed=42, skip_no_positive=True):
    """Resample rows with replacement, recompute the metric; return (point, low, high) = a 95% range.
    skip_no_positive: binary 0/1 labels only. Pass False for multi-class labels."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    s = np.asarray(s)
    point = metric_fn(y, s)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if skip_no_positive and y[idx].sum() == 0:   # a fake window with no positives can't be scored
            continue
        vals.append(metric_fn(y[idx], s[idx]))
    low, high = np.percentile(vals, [2.5, 97.5])
    return point, low, high


def f1_from_cells(tp, fp, fn):
    """F1 from confusion counts (works on arrays); 0 when the class was never true nor predicted."""
    denominator = 2 * tp + fp + fn
    return np.where(denominator > 0, 2 * tp / np.maximum(denominator, 1), 0.0)


def pooled_macro_f1(labels, preds, periods, current, min_labels=100, max_periods=6, n_boot=200, seed=42):
    """Macro-F1 over EVERY class, each class scored over the shortest window that gives it min_labels labels.

    Big classes: the current period only. A small class: the current period plus as many previous ones as
    it needs (at most max_periods). So no class is dropped, and no class is scored on a handful of labels.

    labels, preds, periods: one entry per labelled row; periods sort in time order (e.g. "2025-05").
    Returns (macro_f1, low, high, per-class table). The range: each class's 4 confusion cells are
    resampled as a multinomial, which is the same as resampling its window's rows.
    """
    labels = np.asarray(labels)
    preds = np.asarray(preds)
    periods = np.asarray(periods)
    rng = np.random.default_rng(seed)

    # 1. The periods we may pool, newest first
    past = sorted(set(periods[periods <= current]), reverse=True)[:max_periods]
    classes = sorted(set(labels[np.isin(periods, past)]))

    rows = []
    draws = []
    for c in classes:
        # 2. The shortest window ending at `current` with enough labels of this class
        for k in range(1, len(past) + 1):
            in_window = np.isin(periods, past[:k])
            n_labels = int((labels[in_window] == c).sum())
            if n_labels >= min_labels:
                break

        # 3. Confusion cells for this class in its window, then F1
        y = labels[in_window] == c
        p = preds[in_window] == c
        tp = int((y & p).sum())
        fp = int((~y & p).sum())
        fn = int((y & ~p).sum())
        n = int(in_window.sum())
        f1 = float(f1_from_cells(tp, fp, fn))

        # 4. Bootstrap the 4 cells (tp, fp, fn, the rest)
        cells = rng.multinomial(n, np.array([tp, fp, fn, n - tp - fp - fn]) / n, size=n_boot)
        draws.append(f1_from_cells(cells[:, 0], cells[:, 1], cells[:, 2]))

        rows.append({"class": c, "periods": k, "labels": n_labels, "enough": n_labels >= min_labels, "f1": f1})

    table = pd.DataFrame(rows)
    macro_draws = np.mean(draws, axis=0)
    low, high = np.percentile(macro_draws, [2.5, 97.5])
    return float(table["f1"].mean()), float(low), float(high), table
