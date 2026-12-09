"""Size-aware luck for the ticket signals (Day 12), the same way as fraud on Day 9.

1. Random-row null on the replayed log: a 6,000-row "reference" and a 3,000-row "window" drawn from the SAME
   pool, 200 times. Any distance between them is luck. c = q99 / formula(n, n_ref).
2. The replay judged twice: block lines only (old) vs max(luck(n), block) (new). Reds that disappear were noise.

    python scripts/checks/ticket_luck.py
"""
import copy
from pathlib import Path

import numpy as np
import pandas as pd

from drift.adapters import NeonSource, TicketsAdapter
from drift.adapters.tickets import NEON_TABLES
from drift.components.evaluate import evaluate_window, summarize
from drift.db import get_engine
from drift.metrics.nulls import luck_formula
from drift.metrics.psi import score_from_counts
from drift.profiles.profile import make_profile, window_counts
from drift.spec.loader import load_spec

ROOT = Path(__file__).resolve().parents[2]
SIGNALS = {"team_mix_pred": ("pred", "js"), "conf": ("conf", "psi"), "text_len": ("text_len", "psi"),
           "oov_rate": ("oov_rate", "psi"), "n_placeholders": ("n_placeholders", "psi")}
N_REF, DRAWS = 6000, 200                      # rolling reference = 2 months x 3,000

source = NeonSource(get_engine("DRIFT_JOB_URL"), NEON_TABLES, traffic="replay")
pool = source.read("log", pd.Timestamp("2025-01-01"), pd.Timestamp("2025-06-01"))
print(f"pool: {len(pool):,} replayed tickets")

# ---------- 1. c per signal, at two window sizes ----------
rng = np.random.default_rng(42)
rows = []
for n in [1500, 3000]:
    scores = {name: [] for name in SIGNALS}
    bins = {}
    for _ in range(DRAWS):
        order = rng.permutation(len(pool))
        ref, win = pool.iloc[order[:N_REF]], pool.iloc[order[N_REF:N_REF + n]]
        for name, (column, kind) in SIGNALS.items():
            profile = make_profile(ref[column], kind)
            scores[name].append(score_from_counts(profile["counts"], window_counts(win[column], profile), kind))
            bins[name] = len(profile["cats"]) if kind == "js" else len(profile["edges"]) - 1
    for name, (column, kind) in SIGNALS.items():
        q99 = np.quantile(scores[name], 0.99)
        c = q99 / luck_formula(1.0, bins[name], n, N_REF, kind)
        rows.append({"signal": name, "n": n, "bins": bins[name], "q99": q99, "c": c})
table = pd.DataFrame(rows)
print(table.pivot(index="signal", columns="n", values="c").round(2).to_string())
c_at_3000 = table[table["n"] == 3000].set_index("signal")

# ---------- 2. the replay judged without and with the luck part ----------
old = load_spec(ROOT / "config/monitoring_spec_tickets.yaml")
old["windows"]["min_rows"] = 0                # compare the thresholds only
for sig in old["signals"]:
    sig.pop("luck", None)                     # "old" = block lines only (the spec now has the luck part)
new = copy.deepcopy(old)
for sig in new["signals"]:
    if sig["name"] in SIGNALS:
        kind = SIGNALS[sig["name"]][1]
        sig["luck"] = {"c": round(float(c_at_3000.loc[sig["name"], "c"]), 2), "bins": int(c_at_3000.loc[sig["name"], "bins"])}
        if kind == "js":
            sig["luck"]["form"] = "js"

out = []
for month in ["2025-03", "2025-04", "2025-05"]:          # Jan-Feb have no 2 replayed months before them
    start = pd.Timestamp(month + "-01")
    end = start + pd.DateOffset(months=1)
    for label, spec in [("block only", old), ("with luck", new)]:
        adapter = TicketsAdapter(source, ROOT / "profiles", contracts=spec["data_contracts"])
        results = evaluate_window(adapter, spec, start, end, as_of=end + pd.Timedelta(days=15))
        for r in results:
            if r["signal"] in SIGNALS:
                out.append({"month": month, "spec": label, "signal": r["signal"], "value": r["value"],
                            "amber": r["amber"], "red": r["red"], "level": r["level"]})
        out.append({"month": month, "spec": label, "signal": "WINDOW", "level": summarize(spec, results)[0]})
out = pd.DataFrame(out)
print("\n", out.pivot_table(index=["month", "signal"], columns="spec", values="level", aggfunc="first").to_string())
reds_old = ((out["spec"] == "block only") & (out["level"] == "red") & (out["signal"] != "WINDOW")).sum()
reds_new = ((out["spec"] == "with luck") & (out["level"] == "red") & (out["signal"] != "WINDOW")).sum()
print(f"\nred signals: {reds_old} with block lines only -> {reds_new} with size-aware luck "
      f"({reds_old - reds_new} were noise at 3,000 tickets a month)")
print(out[(out["spec"] == "with luck") & (out["signal"] != "WINDOW")][["month", "signal", "value", "amber", "red"]]
      .round(4).to_string(index=False))
