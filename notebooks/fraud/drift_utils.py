"""Drift scores shared by every fraud notebook (Day 4 onwards).

Moved here from 02_psi.ipynb and 03_tests.ipynb so they are written once.
Fixed choices for the whole project: 10 bins, eps = 0.0001.
"""
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency
from sklearn.metrics import precision_score, recall_score, roc_auc_score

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


# ---------- Day 4: levels and the window rule (moved here from 04_thresholds.ipynb) ----------

def feature_level(score, amber, red):
    """green / amber / red for one score."""
    if score >= red:
        return "red"
    elif score >= amber:
        return "amber"
    else:
        return "green"


def window_level(feature_levels, top_features):
    """One level for a whole window.

    red   = any top feature is red, OR 2+ features are red
    amber = any feature is amber or red
    green = otherwise
    """
    red_count = 0
    top_feature_red = False
    any_amber_or_red = False
    for feature, level in feature_levels.items():
        if level == "red":
            red_count = red_count + 1
            if feature in top_features:
                top_feature_red = True
        if level == "amber" or level == "red":
            any_amber_or_red = True
    if top_feature_red or red_count >= 2:
        return "red"
    elif any_amber_or_red:
        return "amber"
    else:
        return "green"


# ---------- Day 5: bootstrap range (moved here from 05_model_side.ipynb) ----------

def boot_ci(y, s, metric_fn, n_boot=500, seed=42, skip_no_positive=True):
    """Resample rows with replacement, recompute the metric; return (point, low, high) = a 95% range.
    skip_no_positive: binary 0/1 labels only (fraud). Pass False for multi-class labels (tickets)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    s = np.asarray(s)
    point = metric_fn(y, s)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if skip_no_positive and y[idx].sum() == 0:   # a fake window with no frauds can't be scored
            continue
        vals.append(metric_fn(y[idx], s[idx]))
    low, high = np.percentile(vals, [2.5, 97.5])
    return point, low, high


# ---------- Day 6: inject drift and run every detector ----------

def weighted_sample(df, weights, n=70_000, seed=42):
    """n rows drawn WITH replacement, row i with probability weights[i] / sum(weights)."""
    rng = np.random.default_rng(seed)
    p = np.asarray(weights, dtype=float)
    p = p / p.sum()
    idx = rng.choice(len(df), size=n, replace=True, p=p)
    return df.iloc[idx].reset_index(drop=True)


def make_context(reference, val, thresholds, top_features, score_fn, thresh):
    """Everything run_detectors needs, prepared ONCE (rulers, baselines, model).

    reference    : the train split (input-drift baseline)
    val          : the val split (score and performance baseline)
    thresholds   : the loaded config/thresholds_fraud.json
    top_features : the top-3 features by gain
    score_fn     : function(df) -> fraud scores, through the fraud repo's own pipeline
    thresh       : the alert cutoff (0.90)
    """
    ctx = {"thresholds": thresholds["features"], "top_features": top_features,
           "score_fn": score_fn, "thresh": thresh}

    # input rulers: one profile per feature, built on the reference (Day 4)
    ctx["profiles"] = {}
    for feature, kind in FEATURE_KIND.items():
        ctx["profiles"][feature] = make_profile(reference[feature], kind)

    # score ruler: val deciles + tail quantiles + the cutoff (Day 5)
    val_scores = score_fn(val)
    deciles = np.quantile(val_scores, np.linspace(0, 1, 11))
    tail = np.quantile(val_scores, [0.95, 0.99, 0.995, 0.999])
    edges = np.unique(np.concatenate([deciles, tail, [thresh]]))
    edges[0], edges[-1] = -np.inf, np.inf
    ctx["score_edges"] = edges
    ctx["val_score_counts"] = bin_counts_numeric(val_scores, edges)
    ctx["val_score_ids"] = bucket_ids(val_scores, {"kind": "psi", "edges": edges, "counts": ctx["val_score_counts"]})
    ctx["score_q99"] = {}            # filled on demand, one luck level per window size

    # val's behaviour at the cutoff (for the prior-drift check) and its recall range
    y = val["is_fraud"].values
    alert = val_scores >= thresh
    ctx["val_alert_rate"] = alert.mean()
    ctx["val_TPR"] = (alert & (y == 1)).sum() / (y == 1).sum()
    ctx["val_FPR"] = (alert & (y == 0)).sum() / (y == 0).sum()
    recall_at = lambda yy, ss: recall_score(yy, ss >= thresh)
    _, lo, hi = boot_ci(y, val_scores, recall_at, n_boot=200, seed=42)
    ctx["val_recall_lo"] = lo
    ctx["val_recall_hi"] = hi
    return ctx


def score_null_q99(ctx, n, n_draws=200, seed=42):
    """Luck level of the score PSI for a window of n rows: random val rows vs the rest (Day 5). Cached per n."""
    if n in ctx["score_q99"]:
        return ctx["score_q99"][n]
    full = ctx["val_score_counts"]
    ids = ctx["val_score_ids"]
    rng = np.random.default_rng(seed)
    nulls = []
    for _ in range(n_draws):
        # n can be larger than val (e.g. 300k): then the fake window is drawn with replacement
        idx = rng.choice(len(ids), size=n, replace=n > len(ids))
        sample = np.bincount(ids[idx], minlength=len(full))
        rest = full - sample if n <= len(ids) else full
        nulls.append(score_from_counts(rest, sample, "psi"))
    ctx["score_q99"][n] = float(np.quantile(nulls, 0.99))
    return ctx["score_q99"][n]


def run_detectors(win, name, ctx):
    """All signals for one window, measured the same way every time."""
    thresh = ctx["thresh"]
    out = {"scenario": name, "n": len(win), "frauds": int(win["is_fraud"].sum()),
           "fraud_rate_%": win["is_fraud"].mean() * 100}

    # 1. INPUT: each feature's score vs the reference, its level, and the window level (Day 4)
    input_scores = {}
    input_levels = {}
    best_feature = None
    best_ratio = -1.0
    for feature, kind in FEATURE_KIND.items():
        profile = ctx["profiles"][feature]
        score = score_from_counts(profile["counts"], window_counts(win[feature], profile), kind)
        t = ctx["thresholds"][feature]
        input_scores[feature] = float(score)
        input_levels[feature] = feature_level(score, t["amber"], t["red"])
        if t["alert"] and score / t["amber"] > best_ratio:
            best_ratio = score / t["amber"]
            best_feature = feature
    alerting = {}
    for feature in input_levels:
        if ctx["thresholds"][feature]["alert"]:
            alerting[feature] = input_levels[feature]
    out["input_scores"] = input_scores
    out["input_levels"] = input_levels
    out["window_level"] = window_level(alerting, ctx["top_features"])
    out["top_feature"] = best_feature
    out["top_ratio"] = best_ratio            # score / amber of the top feature

    # 2. SCORE: rescore with the fraud repo pipeline; score PSI vs val and its level; alert rate (Day 5)
    scores = ctx["score_fn"](win)
    win_counts = bin_counts_numeric(scores, ctx["score_edges"])
    score_psi = score_from_counts(ctx["val_score_counts"], win_counts, "psi")
    q99 = score_null_q99(ctx, len(win))
    out["score_psi"] = float(score_psi)
    out["score_q99"] = q99
    out["score_level"] = feature_level(score_psi, q99, 2 * q99)
    alert_rate = (scores >= thresh).mean()
    out["alert_rate_%"] = alert_rate * 100
    out["alert_rate_change_%"] = (alert_rate - ctx["val_alert_rate"]) / ctx["val_alert_rate"] * 100

    # 3. PERFORMANCE (needs labels): recall and precision with ranges, the prior-drift check, ROC-AUC (Day 5)
    y = win["is_fraud"].values
    recall_at = lambda yy, ss: recall_score(yy, ss >= thresh)
    prec_at = lambda yy, ss: precision_score(yy, ss >= thresh, zero_division=0)
    out["recall"], out["recall_lo"], out["recall_hi"] = boot_ci(y, scores, recall_at, n_boot=200, seed=42)
    out["precision"], out["precision_lo"], out["precision_hi"] = boot_ci(y, scores, prec_at, n_boot=200, seed=42)
    out["recall_overlaps_val"] = bool((out["recall_lo"] <= ctx["val_recall_hi"]) and (out["recall_hi"] >= ctx["val_recall_lo"]))
    pi = y.mean()
    TPR = ctx["val_TPR"]
    FPR = ctx["val_FPR"]
    out["expected_precision"] = pi * TPR / (pi * TPR + (1 - pi) * FPR)
    out["roc_auc"] = roc_auc_score(y, scores)
    return out


# ---------- Day 9: one threshold rule for every signal (reads one entry of a monitoring spec) ----------

def thresholds_for(sig, n, n_ref):
    """amber, red for one signal at window size n. `sig` is one signal entry from the spec.

    amber = max(luck(n), block, materiality)
    red   = max(2 * luck(n), block_red, materiality_red)

    luck(n) = c * (bins - 1) * (1/n_ref + 1/n): the noise floor, bigger for small windows.
    For direction 'low' (a similarity such as top-100 overlap: LOW is bad) there is no luck part,
    and the most lenient line is the LOWEST one, so min() replaces max().
    """
    direction = sig.get("direction", "high")
    parts_amber = []
    parts_red = []

    # 1. Luck: the noise floor at this window size
    #    PSI grows like (1/n_ref + 1/n); JS is a distance (a square root), so it grows like the square root
    if sig.get("luck"):
        noise = (sig["luck"]["bins"] - 1) * (1 / n_ref + 1 / n)
        if sig["luck"].get("form", "psi") == "js":
            noise = np.sqrt(noise)
        luck = sig["luck"]["c"] * noise
        parts_amber.append(luck)
        parts_red.append(2 * luck)

    # 1b. Luck for signals without a formula: the stored q99 of their null
    if sig.get("luck_q99") is not None:
        parts_amber.append(sig["luck_q99"])
        parts_red.append(2 * sig["luck_q99"])

    # 2. Block: how far a normal month (or week) moves
    if sig.get("block") is not None:
        parts_amber.append(sig["block"])
        if sig.get("block_red") is not None:
            parts_red.append(sig["block_red"])
        elif direction == "high":
            parts_red.append(2 * sig["block"])

    # 3. Materiality: the smallest drift that changes the model's decisions
    if sig.get("materiality") is not None:
        parts_amber.append(sig["materiality"])
        if sig.get("materiality_red") is not None:
            parts_red.append(sig["materiality_red"])
        elif direction == "high":
            parts_red.append(2 * sig["materiality"])

    # 4. A signal with no threshold source can't be judged: fail loudly
    if not parts_amber or not parts_red:
        raise ValueError(f"{sig.get('name')}: needs at least one of luck / block / materiality (and a red line)")

    # 5. The most lenient line wins (fewest false alarms)
    if direction == "high":
        return max(parts_amber), max(parts_red)
    if direction == "low":
        return min(parts_amber), min(parts_red)
    raise ValueError(f"{sig.get('name')}: direction must be 'high' or 'low', got {direction!r}")


def level(value, amber, red, direction="high"):
    """green / amber / red for one value. direction='low' for similarities like top-100 overlap: low is bad."""
    if value is None or np.isnan(value):
        return "insufficient data"
    if direction == "high":
        if value >= red:
            return "red"
        if value >= amber:
            return "amber"
        return "green"
    if direction == "low":
        if value <= red:
            return "red"
        if value <= amber:
            return "amber"
        return "green"
    raise ValueError(f"direction must be 'high' or 'low', got {direction!r}")


def seasonal_downgrade(lvl, value_vs_same_period_last_year, sig):
    """If this window looks like the same period last year, red -> amber with reason 'seasonal'.

    value_vs_same_period_last_year = the same drift score, computed between this window and the same period
    last year (fraud: the same month in the reference; recsys: the same week number in 2019).
    Thresholds don't change per month; only the interpretation does. Never goes to green: it is still shown.
    Returns (level, reason); reason is None when nothing changed.
    """
    explainer = sig.get("seasonal_explainer")
    if not explainer:
        return lvl, None
    if lvl != "red" or value_vs_same_period_last_year is None:
        return lvl, None
    if value_vs_same_period_last_year < explainer["max_vs_last_year"]:
        return "amber", "seasonal"
    return lvl, None


def label_level(value, ci_high, amber_floor, red_floor):
    """Level for a label metric where LOW is bad (recall, macro-F1, precision).

    amber: the whole confidence interval sits below amber_floor (e.g. below val's interval)
    red:   the point value is at or below red_floor (a drop big enough to matter)
    """
    if value is None or np.isnan(value):
        return "insufficient data"
    if value <= red_floor:
        return "red"
    if ci_high < amber_floor:
        return "amber"
    return "green"


# ---------- Day 9: read a monitoring spec and refuse a broken one ----------

SPEC_REQUIRED = {"name", "layer", "kind", "direction", "alert"}
SPEC_LAYERS = {"input", "score", "workload", "label"}


def load_spec(path, model_features=None):
    """Read a monitoring spec (YAML) and stop with a clear message if anything is missing.

    model_features: the features the model uses; each one must appear as a signal.
    """
    import yaml

    with open(path, encoding="utf-8") as f:
        spec = yaml.safe_load(f)

    # 1. The top-level blocks every spec needs
    for block in ["service", "windows", "baselines", "signals", "window_rule", "actions"]:
        if block not in spec:
            raise ValueError(f"{path}: missing block '{block}'")

    for sig in spec["signals"]:
        name = sig.get("name")

        # 2. Every signal has the five basic fields, with allowed values
        missing = SPEC_REQUIRED - sig.keys()
        if missing:
            raise ValueError(f"{name}: missing {sorted(missing)}")
        if sig["direction"] not in {"high", "low"}:
            raise ValueError(f"{name}: direction must be high or low")
        if sig["layer"] not in SPEC_LAYERS:
            raise ValueError(f"{name}: layer must be one of {sorted(SPEC_LAYERS)}")

        # 3. A signal that can alert needs something to compare against
        if sig["alert"] and sig["kind"] != "metric_ci":
            sources = [sig.get("luck"), sig.get("luck_q99"), sig.get("block"), sig.get("materiality")]
            if all(s is None for s in sources):
                raise ValueError(f"{name}: alerting signal needs luck, block or materiality")

        # 4. A label signal must say how long labels take and how many it needs
        if sig["layer"] == "label":
            for key in ["label_delay_days", "min_events"]:
                if key not in sig:
                    raise ValueError(f"{name}: label signal needs {key}")

    # 5. Every model feature is watched (monitor-only is fine, missing is not)
    if model_features is not None:
        names = {sig["name"] for sig in spec["signals"]}
        not_watched = set(model_features) - names
        if not_watched:
            raise ValueError(f"model features missing from the spec: {sorted(not_watched)}")

    return spec
