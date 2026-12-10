"""The weekly drift job: for every service, check it is running the model its profiles were built for, check its log
is complete, compute every signal, store the result, and email only when the level changes.

One service failing never stops the others; a failed or partial run emails about itself.
"""
import json
import logging
import os
import subprocess
import time
import urllib.error
import urllib.request

import pandas as pd

from drift.components.evaluate import evaluate_window, summarize
from drift.components.notify import digest_email, email_kind, job_failure_email, level_change_email
from drift.components.store import INSUFFICIENT, split_reasons

logger = logging.getLogger("drift.job")
RANK = {INSUFFICIENT: -1, "green": 0, "amber": 1, "red": 2}


def git_sha():
    """The commit the job ran from: GitHub sets GITHUB_SHA; locally ask git."""
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"][:12]
    try:
        return subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def window_for(spec, as_of):
    """(start, end) in UTC, ending at as_of's midnight. Weekly services that run Wed-Tue end on a Wednesday."""
    end = pd.Timestamp(as_of)
    end = (end.tz_convert("UTC").tz_localize(None) if end.tzinfo else end).normalize()
    if spec["windows"].get("align") == "wednesday":
        end -= pd.Timedelta(days=(end.weekday() - 2) % 7)      # Monday=0 ... Wednesday=2
    return end - pd.Timedelta(days=spec["windows"]["length_days"]), end


# ---------- talking to the running service ----------

def service_status(spec, wait_seconds=120):
    """/health and /version of the service, merged. Render's free instances take about a minute to wake, so keep
    trying for wait_seconds before calling it a failure. A missing /version (404) is fine: /health may carry the hash."""
    check = spec["service_check"]
    base = os.environ.get(check["url_env"])
    if not base:
        raise RuntimeError(f"{check['url_env']} is not set")
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            status = {}
            for path in ["/health", "/version"]:
                try:
                    with urllib.request.urlopen(base.rstrip("/") + path, timeout=60) as response:
                        status.update(json.load(response))
                except urllib.error.HTTPError as e:
                    if e.code != 404 or path == "/health":
                        raise
            return status
        except (OSError, ValueError) as e:            # URLError / timeout / bad JSON: probably still waking up
            if time.monotonic() > deadline:
                raise RuntimeError(f"{spec['service']} unreachable for {wait_seconds} s: {e}") from e
            time.sleep(10)


def preflight(spec, adapter, status):
    """1. The model hash the service reports vs the one the profiles were built for. None = fine."""
    expected = getattr(adapter, "model_hash", None)
    if expected is None:
        return None                                    # rolling profile: rebuilt from the log for every window
    served = status.get(spec["service_check"]["hash_field"])
    if served is None:
        return {"signal": "model_hash", "level": "amber", "value": None,
                "reason": "model hash unknown: the service doesn't report it yet"}
    if str(served)[:12] != expected[:12]:
        return {"signal": "model_hash", "level": "red", "value": None,
                "reason": f"profile built for another model (profile {expected[:12]}, service {str(served)[:12]})"}
    return {"signal": "model_hash", "level": "green", "value": None, "reason": None}


def log_completeness(spec, status):
    """2. The share of the service's log writes that failed since it started (> max_share: the log is biased)."""
    rule = next((c for c in spec.get("data_contracts", []) if c.get("source") == "health"), None)
    if rule is None:
        return None
    writes, failed = status.get("log_writes"), status.get("log_write_failures")
    if writes is None or failed is None:
        return {"signal": "log_write_failures", "level": "amber", "value": None,
                "reason": "log_write_failures unknown: the API doesn't report it yet"}
    share = failed / writes if writes else 0.0
    if share > rule["max_share"]:
        return {"signal": "log_write_failures", "level": "red", "value": share,
                "reason": f"{share:.1%} of log writes failed (> {rule['max_share']:.0%}): the log is a biased sample"}
    return {"signal": "log_write_failures", "level": "green", "value": share, "reason": None}


def as_result(check):
    return {"layer": "contract", "alert": True, "amber": None, "red": None, "n": None, **check}


# ---------- one service ----------

def windows_to_judge(spec, as_of):
    """[(kind, window)]: the window that just ended, and the one whose labels have just arrived.

    Point in time: labels for the window ending at as_of can't have arrived yet (fraud 60 days late), so judging only
    that window would never compute recall. The matured window is judged again, with every label that arrived by
    as_of, and saved as its own row (same window, newer as_of)."""
    current = window_for(spec, as_of)
    delay = spec.get("labels", {}).get("delay_days")
    if not delay:
        return [("current", current)]
    return [("current", current), ("labels matured", window_for(spec, as_of - pd.Timedelta(days=delay)))]


def judge_window(spec, adapter, window, as_of, checks, prev_signals):
    """(results, level, reasons) for one window. checks: the preflight / log results; a red one skips the maths."""
    blocking = [c for c in checks if c["level"] == "red"]
    if blocking:
        return [as_result(c) for c in checks], "red", [c["reason"] for c in blocking]

    # 3. SIGNALS (data contracts on the window included), 4. LEVEL with the window rule + explainers
    results = evaluate_window(adapter, spec, window[0], window[1], previous=prev_signals, as_of=as_of)
    level, reasons = summarize(spec, results)
    reasons = split_reasons(reasons)

    # An "unknown" check (amber) can raise the level, never lower it
    for c in checks:
        if c["level"] == "amber":
            reasons.insert(0, c["reason"])
            if RANK[level] < RANK["amber"]:
                level = "amber"
    return results + [as_result(c) for c in checks], level, reasons


# ---------- Day 13: a red label layer may ask for a challenger ----------

def retrain_wanted(spec, results, prev_signals):
    """actions.red.retrain: a label-layer signal red in this window AND in the window before. Input or score drift
    alone never retrains: December 2020 was prior drift with a healthy model, and a retrain can't fix that."""
    if not spec.get("actions", {}).get("red", {}).get("retrain"):
        return False
    label = {s["name"] for s in spec["signals"] if s.get("layer") == "label"}
    red_now = any(r["signal"] in label and r["level"] == "red" for r in results)
    red_before = any(prev_signals.get(name) == "red" for name in label)
    return red_now and red_before


def request_retrain(store, dispatcher, service, as_of, report_id):
    """Claim the request first (the alerts table's unique key: one request per service and as_of), then dispatch."""
    if not store.record_alert(service, as_of, "retrain", None, "red"):
        logger.info("%s: challenger already requested for %s", service, as_of.date())
        return
    try:
        dispatcher(service, as_of, report_id)
    except Exception:
        store.alert_sent(service, as_of, "retrain", "red", "failed")
        raise
    store.alert_sent(service, as_of, "retrain", "red", "sent")


# ---------- the run ----------

def run(specs, adapters, store, notifier, as_of, trigger="manual", dry_run=True, replay_kind=None, statuses_from=None,
        links_for=None, digest=False, dispatcher=None):
    """Run every service. statuses_from(spec) -> the service's status dict (None: no running service to ask, as in a
    backfill over old logs). links_for(service, window_end) -> {"name": url}. dispatcher(service, as_of, report_id)
    starts a challenger (Day 13; None = never). Returns {service: "ok" | "failed: ..."}."""
    as_of = pd.Timestamp(as_of)
    run_id = store.start_run(trigger, as_of, git_sha(), dry_run)
    send_emails = trigger != "backfill"                # history never emails
    statuses, summary = {}, []
    for name, spec in specs.items():
        try:
            adapter = adapters[name]
            # 1-2. PREFLIGHT (model hash) and LOG COMPLETENESS, asked once per service
            checks = []
            if statuses_from and "service_check" in spec:
                status = statuses_from(spec)
                if hasattr(adapter, "use_model"):          # Day 13: the profiles of the model actually serving
                    adapter.use_model(status.get(spec["service_check"]["hash_field"]))
                checks = [c for c in (preflight(spec, adapter, status), log_completeness(spec, status)) if c]

            for kind, window in windows_to_judge(spec, as_of):
                # Current window: compared with the window before it. Matured window: with its own earlier look
                # (made before its labels arrived), so the email says "the same window, now with labels".
                before = window[1] if kind == "current" else window[1] + pd.Timedelta(seconds=1)
                prev, _ = store.previous(name, before, replay_kind)
                _, prev_signals = store.previous(name, window[1], replay_kind)      # "amber 2 in a row"
                results, level, reasons = judge_window(spec, adapter, window, as_of, checks, prev_signals)
                if kind != "current":
                    reasons.append(f"re-checked with the labels that arrived by {as_of:%Y-%m-%d}")

                # Day 13: ask for a challenger? (the decision is written into the report's reasons)
                retrain = False
                if send_emails and retrain_wanted(spec, results, prev_signals):
                    days = spec["actions"]["red"]["retrain"]["cooldown_days"]
                    last = store.last_retrain(name, as_of - pd.Timedelta(days=days), as_of)
                    if last is not None:
                        reasons.append(f"retrain skipped: cooldown ({days} days; last request {last:%Y-%m-%d})")
                    elif dry_run or dispatcher is None:
                        reasons.append("retrain wanted: label layer red 2 windows in a row (not requested: dry run)")
                    else:
                        retrain = True
                        reasons.append("retrain requested: label layer red 2 windows in a row (challenger workflow)")

                # 5. SAVE (one transaction)
                report_id = store.save_report(run_id, name, window, as_of, results, level, reasons, prev, replay_kind)
                if retrain:
                    request_retrain(store, dispatcher, name, as_of, report_id)
                if kind == "current":
                    summary.append({"service": name, "level": level, "window": window, "reasons": reasons})
                logger.info("%s %s %s..%s: %s (was %s) %s", name, kind, window[0].date(), window[1].date(), level,
                            prev, "; ".join(reasons))

                # 6. ALERT: only on a change, and only once (the alerts table refuses a second row)
                change = email_kind(prev, level)
                if send_emails and change:
                    action = "none: the issue has ended" if level == "green" else                         spec["actions"].get(level, {}).get("what", "see the report")
                    links = links_for(name, window[1]) if links_for else {}
                    message = level_change_email(name, window, prev, level, results, reasons, action, links)
                    key = f"change/{name}/{window[1]:%Y-%m-%d}/{level}"
                    deliver(store, notifier, dry_run, message, key, name, window[1], "change", prev, level)
            statuses[name] = "ok"
        except Exception as e:
            logger.exception("%s failed", name)        # never stop the other services
            statuses[name] = f"failed: {type(e).__name__}: {e}"

    status = "ok" if all(v == "ok" for v in statuses.values()) else "partial"
    if statuses and all(v != "ok" for v in statuses.values()):
        status = "failed"
    store.finish_run(run_id, status, None if status == "ok" else json.dumps(statuses))
    if send_emails and status != "ok":                 # the monitor reports on itself
        deliver(store, notifier, dry_run, job_failure_email(statuses), f"job_failure/{as_of:%Y-%m-%d}",
                "job", as_of, "job_failure", None, None)
    if send_emails and digest and summary:
        deliver(store, notifier, dry_run, digest_email(summary), f"digest/{as_of:%Y-%m-%d}",
                "all", as_of, "digest", None, None)
    return statuses


def deliver(store, notifier, dry_run, message, key, service, window_end, kind, from_level, to_level):
    """Claim the alert row first (False = already sent: stop), then send, then record the outcome.
    A dry run claims nothing, so a later real run still sends."""
    subject, html_body, text = message
    if dry_run:                                        # never even reaches the notifier (its own dry_run is a 2nd guard)
        logger.info("DRY RUN email: %s", subject)
        return
    if not store.record_alert(service, window_end, kind, from_level, to_level):
        logger.info("already sent: %s", subject)
        return
    try:
        provider_id = notifier.send(subject, html_body, text, key)
    except Exception:
        store.alert_sent(service, window_end, kind, to_level, "failed")     # the next run may retry it
        raise
    store.alert_sent(service, window_end, kind, to_level, "sent", provider_id)
