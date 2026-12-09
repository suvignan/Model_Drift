"""The weekly job on fixtures: MemoryStore, a notifier that records, no network."""
import pandas as pd
import pytest

from drift.adapters import FraudAdapter
from drift.components.drift_job import run, window_for
from drift.components.notify import ResendNotifier, email_kind
from drift.components.store import MemoryStore
from drift.spec.loader import load_spec
from tests.conftest import SPECS, fraud_adapter

FEB_1, FEB_2 = pd.Timestamp("2021-02-01"), pd.Timestamp("2021-02-02")


class Recorder:
    def __init__(self):
        self.subjects = []

    def send(self, subject, html_body, text, key):
        self.subjects.append(subject)
        return f"id-{len(self.subjects)}"


def spec():
    s = load_spec(SPECS / "valid_fraud.yaml")
    s["windows"]["length_days"] = 31                   # Feb 1 -> the fixture month, Jan 2021
    return s


def job(store, notifier, folder, as_of, dry_run=False):
    s = spec()
    return run({"fraud": s}, {"fraud": fraud_adapter(folder, s)}, store, notifier, as_of, dry_run=dry_run)


def test_rerun_is_idempotent():
    store, notifier = MemoryStore(), Recorder()
    job(store, notifier, "fraud_shift", FEB_1)
    job(store, notifier, "fraud_shift", FEB_1)
    assert len(store.reports) == 1
    assert len(notifier.subjects) == 1 and notifier.subjects[0].startswith("[RED] fraud: amt")


def test_no_email_when_level_unchanged():
    store, notifier = MemoryStore(), Recorder()
    job(store, notifier, "fraud_shift", FEB_1)
    job(store, notifier, "fraud_shift", FEB_2)          # the next window, still red
    assert len(store.reports) == 2 and len(notifier.subjects) == 1


def test_recovery_email():
    store, notifier = MemoryStore(), Recorder()
    job(store, notifier, "fraud_shift", FEB_1)
    job(store, notifier, "fraud", FEB_2)
    assert len(notifier.subjects) == 2
    assert notifier.subjects[1].startswith("[GREEN] fraud recovered from RED")


def test_service_failure_isolated(tickets_adapter):
    class Broken:
        def load_window(self, start, end):
            raise ConnectionError("Neon down")

        def profiles(self):
            return {}

    adapter, tickets_spec = tickets_adapter
    tickets_spec["windows"]["length_days"] = 31
    store, notifier = MemoryStore(), Recorder()
    statuses = run({"fraud": spec(), "tickets": tickets_spec}, {"fraud": Broken(), "tickets": adapter}, store,
                   notifier, pd.Timestamp("2025-04-01"), dry_run=False)
    assert statuses["tickets"] == "ok" and statuses["fraud"].startswith("failed: ConnectionError")
    assert [r["service"] for r in store.reports.values()] == ["tickets"]
    assert store.runs[1]["status"] == "partial"
    assert notifier.subjects[-1] == "[JOB FAILED] drift job: fraud"


def test_model_hash_mismatch_is_red():
    class Hashed(FraudAdapter):
        model_hash = "72b46678548f"

        def load_window(self, start, end):
            raise AssertionError("the maths must not run")

    s = spec()
    s["service_check"] = {"url_env": "FRAUD_URL", "hash_field": "model_version"}
    other_model = {"model_version": "0123456789ab", "log_writes": 100, "log_write_failures": 0}
    store, notifier = MemoryStore(), Recorder()
    statuses = run({"fraud": s}, {"fraud": Hashed(None, ".")}, store, notifier, FEB_1, dry_run=False,
                   statuses_from=lambda spec: other_model)
    report = next(iter(store.reports.values()))
    assert statuses == {"fraud": "ok"}
    assert report["level"] == "red" and "profile built for another model" in report["reasons"][0]


def test_log_write_failures_above_1_percent_is_red():
    class Hashed(FraudAdapter):
        model_hash = "72b46678548f"

    s = spec()
    s["service_check"] = {"url_env": "FRAUD_URL", "hash_field": "model_version"}
    s["data_contracts"].append({"field": "log_write_failures", "rule": "max_share", "max_share": 0.01,
                                "source": "health"})
    lossy = {"model_version": "72b46678548f", "log_writes": 1000, "log_write_failures": 130}
    store = MemoryStore()
    run({"fraud": s}, {"fraud": Hashed(None, ".")}, store, Recorder(), FEB_1, dry_run=False,
        statuses_from=lambda spec: lossy)
    report = next(iter(store.reports.values()))
    assert report["level"] == "red" and "13.0% of log writes failed" in report["reasons"][0]


def test_dry_run_never_calls_resend(monkeypatch):
    import resend

    def boom(*args, **kwargs):
        raise AssertionError("resend.Emails.send was called in a dry run")

    monkeypatch.setattr(resend.Emails, "send", boom)
    store = MemoryStore()
    live_notifier = ResendNotifier("re_test", "alerts@example.com", "me@example.com", dry_run=False)
    job(store, live_notifier, "fraud_shift", FEB_1, dry_run=True)       # the job's dry run alone must stop it
    assert store.alerts == {}                          # a dry run claims nothing, so a real run still sends


@pytest.mark.parametrize("prev, level, kind", [
    ("green", "amber", "worse"), ("amber", "red", "worse"), ("green", "red", "worse"),
    ("red", "amber", "recovered"), ("amber", "green", "recovered"), ("red", "green", "recovered"),
    ("amber", "amber", None), ("red", "red", None),
    ("red", "insufficient data", None), (None, "green", None), (None, "red", "worse"),
])
def test_when_to_email(prev, level, kind):
    assert email_kind(prev, level) == kind


def test_recsys_window_ends_on_a_wednesday():
    weekly = {"windows": {"length_days": 7, "align": "wednesday"}}
    start, end = window_for(weekly, pd.Timestamp("2026-12-08 15:00"))   # a Tuesday afternoon
    assert (start, end) == (pd.Timestamp("2026-11-25"), pd.Timestamp("2026-12-02"))


def test_labels_are_judged_on_the_window_that_matured():
    from drift.components.drift_job import windows_to_judge

    tickets = {"windows": {"length_days": 28}, "labels": {"delay_days": 14}}
    judged = windows_to_judge(tickets, pd.Timestamp("2025-05-01"))
    assert judged == [("current", (pd.Timestamp("2025-04-03"), pd.Timestamp("2025-05-01"))),
                      ("labels matured", (pd.Timestamp("2025-03-20"), pd.Timestamp("2025-04-17")))]
