"""Day 13: when the drift job asks for a challenger. MemoryStore + a dispatcher that records; the window's judgement
is faked so each test can say exactly which layer is red."""
import pandas as pd

from drift.components import drift_job
from drift.components.store import MemoryStore
from drift.spec.loader import load_spec
from tests.conftest import SPECS

DAY = pd.Timedelta(days=1)
FEB_1 = pd.Timestamp("2021-02-01")


def spec():
    s = load_spec(SPECS / "valid_fraud.yaml")
    s["windows"]["length_days"] = 7
    s["actions"]["red"]["retrain"] = {"when": ["label layer red", "2 consecutive red windows"], "cooldown_days": 7}
    return s


def fake_judge(red_layer):
    """A window whose only red signal is in `red_layer` (None = all green)."""
    def judge(spec, adapter, window, as_of, checks, prev_signals):
        level = "red" if red_layer else "green"
        results = [{"signal": "recall", "layer": "label", "value": 0.5, "amber": None, "red": None,
                    "level": "red" if red_layer == "label" else "green", "reason": None},
                   {"signal": "amt", "layer": "input", "value": 0.3, "amber": None, "red": None,
                    "level": "red" if red_layer == "input" else "green", "reason": None}]
        return results, level, [f"{red_layer} red"] if red_layer else []
    return judge


class Mailbox:
    def send(self, subject, html_body, text, key):
        return "id"


def week(monkeypatch, store, dispatched, as_of, red_layer, dry_run=False):
    monkeypatch.setattr(drift_job, "judge_window", fake_judge(red_layer))
    dispatcher = lambda service, as_of, report_id: dispatched.append((service, as_of.date(), report_id))  # noqa: E731
    drift_job.run({"fraud": spec()}, {"fraud": object()}, store, Mailbox(), as_of, dry_run=dry_run,
                  dispatcher=dispatcher)


def reasons(store):
    return [r["reasons"][-1] for r in store.reports.values()]


def test_red_twice_dispatches_once_then_cooldown_then_green(monkeypatch):
    store, dispatched = MemoryStore(), []
    week(monkeypatch, store, dispatched, FEB_1, "label")              # 1st red label window: not yet
    week(monkeypatch, store, dispatched, FEB_1 + 7 * DAY, "label")    # 2nd in a row: one challenger
    print("after 2 red weeks:", dispatched)
    assert len(dispatched) == 1 and dispatched[0][:2] == ("fraud", (FEB_1 + 7 * DAY).date())

    week(monkeypatch, store, dispatched, FEB_1 + 9 * DAY, "label")    # red again 2 days later: cooldown
    print("2 days later:", reasons(store)[-1])
    assert len(dispatched) == 1 and reasons(store)[-1].startswith("retrain skipped: cooldown")

    week(monkeypatch, store, dispatched, FEB_1 + 16 * DAY, None)      # green
    assert len(dispatched) == 1


def test_input_drift_alone_never_retrains(monkeypatch):
    store, dispatched = MemoryStore(), []
    for k in range(3):
        week(monkeypatch, store, dispatched, FEB_1 + 7 * k * DAY, "input")
    assert dispatched == []


def test_dry_run_never_dispatches(monkeypatch):
    store, dispatched = MemoryStore(), []
    week(monkeypatch, store, dispatched, FEB_1, "label")
    week(monkeypatch, store, dispatched, FEB_1 + 7 * DAY, "label")       # a real run: requests one
    week(monkeypatch, store, dispatched, FEB_1 + 30 * DAY, "label", dry_run=True)
    assert len(dispatched) == 1


def test_a_recent_model_decision_also_counts_for_the_cooldown(monkeypatch):
    store, dispatched = MemoryStore(), []
    store.decisions.append({"service": "fraud", "as_of": FEB_1 + 5 * DAY})   # a challenger judged by hand
    week(monkeypatch, store, dispatched, FEB_1, "label")
    week(monkeypatch, store, dispatched, FEB_1 + 7 * DAY, "label")
    assert dispatched == [] and reasons(store)[-1].startswith("retrain skipped: cooldown")
