"""Read a monitoring spec (YAML) and refuse a broken one with a clear message."""
import yaml

SPEC_REQUIRED = {"name", "layer", "kind", "direction", "alert"}
SPEC_LAYERS = {"input", "score", "workload", "label"}


def load_spec(path, model_features=None):
    """Read a monitoring spec (YAML) and stop with a clear message if anything is missing.

    model_features: the features the model uses; each one must appear as a signal.
    """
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

        # 4. A label signal must say how long labels take and how many it needs. The delay has ONE source:
        #    the spec's labels block, which the label-arrival code also reads; a different copy is refused.
        if sig["layer"] == "label":
            shared = spec.get("labels", {}).get("delay_days")
            if shared is not None and sig.get("label_delay_days", shared) != shared:
                raise ValueError(f"{name}: label_delay_days {sig['label_delay_days']} differs from labels.delay_days "
                                 f"{shared}, which the label-arrival code uses")
            if shared is not None:
                sig["label_delay_days"] = shared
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
