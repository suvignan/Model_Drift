"""Evaluate one window of any service against its spec. The seed of Day 12's drift job.

No service names in here: everything service-specific comes from the adapter and the spec.
"""
from drift.metrics.psi import score_from_counts
from drift.metrics.thresholds import (apply_persistence, apply_prior_explainer, judge_signal, thresholds_for,
                                      window_verdict)
from drift.profiles.profile import window_counts


def find_profile(profiles, feature):
    """The first profile that has this feature, or None."""
    for profile in profiles.values():
        if feature in profile["features"]:
            return profile
    return None


def generic_value(sig, data, profiles):
    """PSI / JS of column sig['name'] against the profile that holds it, plus that profile's row count."""
    profile = find_profile(profiles, sig["name"])
    if profile is None or sig["kind"] not in ("psi", "js") or sig["name"] not in data:
        return None, None
    feature = profile["features"][sig["name"]]
    counts = window_counts(data[sig["name"]], feature)
    return score_from_counts(feature["counts"], counts, feature["kind"]), profile["source"]["rows"]


def evaluate_window(adapter, spec, start, end, previous=None, as_of=None) -> list[dict]:
    """For every signal in spec: value, amber, red, level, reason. No service names in here.

    previous: {signal: level} of the window before (for 'amber 2 in a row'); None = first window.
    as_of:    the moment the job runs (default: the window's end). Labels that arrived later are not used:
              with a 60-day label delay, a job run on 1 March has no labels yet for February: 'insufficient data'.
    """
    if as_of is None:
        as_of = end
    window = adapter.load_window(start, end)
    profiles = adapter.profiles()
    labels = None
    labels_loaded = False

    # Too few rows: the drift maths would mostly measure noise, so the window is not judged (never green).
    # Label signals keep their own minimum (min_events).
    n = adapter.window_size(window) if hasattr(adapter, "window_size") else len(window)
    min_rows = spec.get("windows", {}).get("min_rows", 0)
    too_small = n < min_rows
    small_reason = f"n={n:,} < min_rows={min_rows:,}"

    values = {}
    judged = {}
    lines = {}
    for sig in spec["signals"]:
        if not sig.get("active", True):
            continue
        if too_small and sig["layer"] != "label":
            judged[sig["name"]] = ("insufficient data", small_reason)
            values[sig["name"]] = None
            lines[sig["name"]] = (None, None)
            continue

        # 1. Which data: label signals read the (late) labels, the rest read the window
        data = window
        if sig["layer"] == "label":
            if not labels_loaded:
                labels = adapter.load_labels(start, end, as_of)
                labels_loaded = True
            data = labels

        # 2. The value: the adapter's own signal first, otherwise the generic PSI / JS
        value = None
        n_ref = None
        last_year = None
        if data is not None:
            value = adapter.custom_signal(sig, data)
            if value is None:
                value, n_ref = generic_value(sig, data, profiles)
        if isinstance(value, dict) and sig["layer"] != "label":
            last_year = value.get("last_year")
            n_ref = value.get("n_ref", n_ref)
            value = value["value"]

        # 3. Level (thresholds need n_ref only for the luck part)
        judged[sig["name"]] = judge_signal(sig, value, len(window), n_ref, last_year)
        values[sig["name"]] = value
        lines[sig["name"]] = (None, None)
        if sig["layer"] == "label" and isinstance(value, dict):
            lines[sig["name"]] = (value.get("amber_floor"), value.get("red_floor"))
        elif value is not None and judged[sig["name"]][0] != "shown" and (n_ref or not sig.get("luck")):
            lines[sig["name"]] = thresholds_for(sig, len(window), n_ref)

    # 4. Rules that look at several signals or windows
    judged = apply_persistence(spec, judged, previous or {})
    judged = apply_prior_explainer(spec, judged)

    results = []
    for sig in spec["signals"]:
        name = sig["name"]
        if name not in judged:
            continue
        value = values[name]
        if isinstance(value, dict):
            value = value["value"]
        results.append({"signal": name, "layer": sig["layer"], "alert": sig["alert"], "value": value,
                        "amber": lines[name][0], "red": lines[name][1],
                        "level": judged[name][0], "reason": judged[name][1], "n": n})

    # 5. Data contracts, if the adapter has them
    if hasattr(adapter, "contracts"):
        ok = adapter.contracts(window)
        results.append({"signal": "data_contracts", "layer": "contract", "alert": True, "value": float(ok),
                        "amber": None, "red": None, "level": "green" if ok else "red",
                        "reason": None if ok else "data contract failed", "n": n})
    return results


def summarize(spec, results):
    """(window level, reasons) from evaluate_window's results, using the spec's window rule."""
    judged = {}
    contracts_ok = True
    for r in results:
        if r["layer"] == "contract":
            contracts_ok = r["level"] == "green"
        else:
            judged[r["signal"]] = (r["level"], r["reason"])
    return window_verdict(spec, judged, contracts_ok)
