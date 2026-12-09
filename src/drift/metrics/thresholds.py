"""From a score to a level: one threshold rule, the explainers, and the window rule. Reads spec entries only."""
import numpy as np

from drift.metrics.nulls import luck_formula


# ---------- Day 4: levels and the simple window rule ----------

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


# ---------- Day 9: one threshold rule for every signal ----------

def thresholds_for(sig, n, n_ref):
    """amber, red for one signal at window size n. `sig` is one signal entry from the spec.

    amber = max(luck(n), block, materiality)
    red   = max(2 * luck(n), block_red, materiality_red)

    For direction 'low' (a similarity such as top-100 overlap: LOW is bad) there is no luck part,
    and the most lenient line is the LOWEST one, so min() replaces max().
    """
    direction = sig.get("direction", "high")
    parts_amber = []
    parts_red = []

    # 1. Luck: the noise floor at this window size
    if sig.get("luck"):
        luck = luck_formula(sig["luck"]["c"], sig["luck"]["bins"], n, n_ref, sig["luck"].get("form", "psi"))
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
    last year (the same month or the same week number). Never goes to green: it is still shown.
    Returns (level, reason); reason is None when nothing changed.
    """
    explainer = sig.get("seasonal_explainer")
    if not explainer:
        return lvl, None
    if lvl != "red" or value_vs_same_period_last_year is None:
        return lvl, None
    # Form 2: the signal's own value in the same period last year; was that period unusual for ITS year?
    if "last_year_beyond" in explainer:
        last = value_vs_same_period_last_year
        if sig.get("direction", "high") == "high":
            unusual = last >= explainer["last_year_beyond"]
        else:
            unusual = last <= explainer["last_year_beyond"]
        return ("amber", "seasonal") if unusual else (lvl, None)
    # Form 1: the distance between this period and the same period last year is small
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


# ---------- Day 9: judge every signal of a window, then the whole window ----------

def judge_signal(sig, value, n, n_ref, last_year=None):
    """(level, reason) for one signal. Label values are dicts: value, hi, events, amber_floor, red_floor."""
    # Not measured (yet) -> no level
    if value is None:
        return "insufficient data", None

    # Monitor-only signal without any threshold: shown in the report, no level
    if all(sig.get(key) is None for key in ["luck", "luck_q99", "block", "materiality"]) and sig["kind"] != "metric_ci":
        return "shown", None

    # Label metrics: value + confidence interval vs floors, after a minimum number of events
    if sig["layer"] == "label":
        if value["events"] < sig["min_events"]:
            return "insufficient data", f"{value['events']} events"
        if sig["kind"] == "metric_ci":
            return label_level(value["value"], value["hi"], value["amber_floor"], value["red_floor"]), None
        value = value["value"]

    # Everything else: one threshold rule, then the seasonal check
    amber, red = thresholds_for(sig, n, n_ref)
    lvl = level(value, amber, red, sig["direction"])
    return seasonal_downgrade(lvl, last_year, sig)


def window_verdict(spec, judged, contracts_ok):
    """(level, reasons) for one window. judged: {signal name: (level, reason)}."""
    rule = spec["window_rule"]["red"]
    by_name = {sig["name"]: sig for sig in spec["signals"]}

    # Only signals that can alert decide the level
    alerting = {}
    for name, (lvl, reason) in judged.items():
        if by_name[name]["alert"] and by_name[name].get("active", True):
            alerting[name] = lvl

    red_inputs = [name for name, lvl in alerting.items() if lvl == "red" and by_name[name]["layer"] == "input"]
    red_other = [name for name, lvl in alerting.items() if lvl == "red" and by_name[name]["layer"] in rule["red_layers"]]
    red_top = [name for name in rule["top_features"] if alerting.get(name) == "red"]

    if not contracts_ok:
        verdict = "red"
    elif red_top or red_other or len(red_inputs) >= rule["min_red_inputs"]:
        verdict = "red"
    elif any(lvl in ("amber", "red") for lvl in alerting.values()):
        verdict = "amber"
    elif any(lvl == "insufficient data" and by_name[name]["layer"] != "label" for name, lvl in alerting.items())             or not any(lvl == "green" for lvl in alerting.values()):
        verdict = "insufficient data"          # an alerting input / score wasn't judged (too few rows, no reference):
                                               # never green. Labels may lag (point in time), so they don't block it.
    else:
        verdict = "green"

    # Reasons: every signal that isn't green, with why
    reasons = [] if contracts_ok else ["data contract failed"]
    for name, (lvl, reason) in judged.items():
        if lvl in ("green", "shown"):
            continue
        if lvl == "insufficient data" and (not by_name[name]["alert"] or reason and reason.startswith("n=")):
            continue                           # small-window reasons are given once, below
        note = reason or ""
        if by_name[name]["layer"] == "workload":
            note = "workload, to ops"
        elif not by_name[name]["alert"]:
            note = "monitor-only"
        reasons.append(f"{name} {lvl}" + (f" ({note})" if note else ""))
    small = [reason for lvl, reason in judged.values() if reason and reason.startswith("n=")]
    if small:
        reasons.insert(0, small[0])
    return verdict, "; ".join(reasons)


def apply_persistence(spec, judged, previous):
    """A label signal amber after an amber (or red) window becomes red: one miss can be luck, two is a trend."""
    for sig in spec["signals"]:
        name = sig["name"]
        if name not in judged:
            continue
        lvl, reason = judged[name]
        if sig.get("amber_in_a_row_for_red") and lvl == "amber" and previous.get(name) in ("amber", "red"):
            judged[name] = ("red", "amber 2 in a row")
    return judged


def apply_prior_explainer(spec, judged):
    """Score red, but the labels say the model is healthy -> amber, 'prior drift'."""
    for sig in spec["signals"]:
        explainer = sig.get("prior_explainer")
        if not explainer or judged.get(sig["name"], ("",))[0] != "red":
            continue
        if all(judged[need][0] == "green" for need in explainer["needs_green"]):
            judged[sig["name"]] = ("amber", "prior drift, labels healthy")
    return judged
