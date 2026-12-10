"""Where the job's decisions are stored. Same pattern as the sources (Day 10): one interface, two stores.

NeonStore writes the drift schema (the drift_job login); MemoryStore keeps dicts, so the tests never need Neon.
"""
from typing import Protocol

import pandas as pd
from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from drift.db import Alert, ModelDecision, Report, Run, SignalValue

INSUFFICIENT = "insufficient data"


class ReportStore(Protocol):
    def start_run(self, trigger, as_of, git_sha, dry_run) -> int: ...

    def previous(self, service, before, replay_kind=None) -> tuple[str | None, dict]: ...
    #   (level, {signal: level}) of the latest earlier window, from runs that could email (dry runs never count),
    #   skipping "insufficient data" (so insufficient -> red compares with the level before it). (None, {}) if none.

    def save_report(self, run_id, service, window, as_of, results, level, reasons, prev_level, replay_kind) -> int: ...
    #   One transaction. Same (service, window end, as_of, replay_kind) again = update, never a second row. -> its id

    def last_retrain(self, service, since, until): ...
    #   Day 13 cooldown: the as_of of the latest challenger request or model decision in (since, until], or None.

    def record_alert(self, service, window_end, kind, from_level, to_level) -> bool: ...
    #   False = this email was already sent: the caller must not send it.

    def alert_sent(self, service, window_end, kind, to_level, status, provider_id=None) -> None: ...

    def finish_run(self, run_id, status, error=None) -> None: ...


def split_reasons(reasons):
    return [r for r in reasons.split("; ") if r] if isinstance(reasons, str) else list(reasons or [])


def number(x):
    """numpy / None -> a plain float or None (JSON and Postgres both want that)."""
    return None if x is None or pd.isna(x) else float(x)


# ---------- for pytest ----------

class MemoryStore:
    def __init__(self):
        self.runs = {}
        self.reports = {}        # (service, window_end, as_of, replay_kind) -> report dict
        self.alerts = {}         # (service, window_end, to_level, kind) -> alert dict
        self.decisions = []      # model_decisions rows (Day 13), as dicts with service and as_of

    def start_run(self, trigger, as_of, git_sha, dry_run=True):
        run_id = len(self.runs) + 1
        self.runs[run_id] = {"trigger": trigger, "as_of": as_of, "git_sha": git_sha, "dry_run": dry_run,
                             "status": "running", "error": None}
        return run_id

    def previous(self, service, before, replay_kind=None):
        earlier = [r for r in self.reports.values()
                   if r["service"] == service and r["window_end"] < before and r["replay_kind"] == replay_kind
                   and not self.runs[r["run_id"]]["dry_run"] and r["level"] != INSUFFICIENT]
        if not earlier:
            return None, {}
        last = max(earlier, key=lambda r: (r["window_end"], r["as_of"]))
        return last["level"], {s["signal"]: s["level"] for s in last["signals"]}

    def save_report(self, run_id, service, window, as_of, results, level, reasons, prev_level, replay_kind=None):
        key = (service, window[1], as_of, replay_kind)
        self.reports[key] = {"run_id": run_id, "service": service, "window_start": window[0], "window_end": window[1],
                             "as_of": as_of, "level": level, "prev_level": prev_level, "reasons": split_reasons(reasons),
                             "replay_kind": replay_kind, "signals": results}
        return list(self.reports).index(key) + 1

    def last_retrain(self, service, since, until):
        times = [k[1] for k in self.alerts if k[0] == service and k[3] == "retrain"]
        times += [d["as_of"] for d in self.decisions if d["service"] == service]
        times = [t for t in times if since < t <= until]
        return max(times) if times else None

    def record_alert(self, service, window_end, kind, from_level, to_level):
        key = (service, window_end, to_level, kind)
        if key in self.alerts and self.alerts[key]["status"] != "failed":
            return False
        self.alerts[key] = {"from_level": from_level, "status": "pending", "provider_id": None}
        return True

    def alert_sent(self, service, window_end, kind, to_level, status, provider_id=None):
        self.alerts[(service, window_end, to_level, kind)].update(status=status, provider_id=provider_id)

    def finish_run(self, run_id, status, error=None):
        self.runs[run_id].update(status=status, error=error)


# ---------- production: Neon, through the ORM ----------

class NeonStore:
    def __init__(self, engine):
        self.engine = engine                     # drift.db.get_engine("DRIFT_JOB_URL")

    def start_run(self, trigger, as_of, git_sha, dry_run=True):
        with self.engine.begin() as conn:
            return conn.execute(insert(Run).values(trigger=trigger, as_of=as_of, git_sha=git_sha, dry_run=dry_run)
                                .returning(Run.run_id)).scalar_one()

    def previous(self, service, before, replay_kind=None):
        query = (select(Report.id, Report.level).join(Run, Run.run_id == Report.run_id)
                 .where(Report.service == service, Report.window_end < before, Report.level != INSUFFICIENT,
                        Report.replay_kind.is_not_distinct_from(replay_kind), Run.dry_run.is_(False))
                 .order_by(Report.window_end.desc(), Report.as_of.desc()).limit(1))
        with self.engine.connect() as conn:
            last = conn.execute(query).first()
            if last is None:
                return None, {}
            signals = conn.execute(select(SignalValue.signal, SignalValue.level)
                                   .where(SignalValue.report_id == last.id)).all()
        return last.level, dict(signals)

    def save_report(self, run_id, service, window, as_of, results, level, reasons, prev_level, replay_kind=None):
        row = {"run_id": run_id, "service": service, "window_start": window[0], "window_end": window[1],
               "as_of": as_of, "level": level, "prev_level": prev_level, "reasons": split_reasons(reasons),
               "replay_kind": replay_kind}
        upsert = pg_insert(Report).values(**row)
        upsert = upsert.on_conflict_do_update(constraint="reports_one_per_window",
                                              set_={k: upsert.excluded[k] for k in
                                                    ["run_id", "window_start", "level", "prev_level", "reasons"]})
        with self.engine.begin() as conn:                           # the report and its signals, or nothing
            report_id = conn.execute(upsert.returning(Report.id)).scalar_one()
            conn.execute(delete(SignalValue).where(SignalValue.report_id == report_id))
            conn.execute(insert(SignalValue), [
                {"report_id": report_id, "signal": r["signal"], "layer": r["layer"], "value": number(r["value"]),
                 "amber": number(r["amber"]), "red": number(r["red"]), "level": r["level"], "reason": r["reason"],
                 "n": r.get("n")} for r in results])
        return report_id

    def last_retrain(self, service, since, until):
        requested = (select(func.max(Alert.window_end))
                     .where(Alert.service == service, Alert.kind == "retrain", Alert.window_end > since,
                            Alert.window_end <= until))
        decided = (select(func.max(ModelDecision.as_of))
                   .where(ModelDecision.service == service, ModelDecision.as_of > since, ModelDecision.as_of <= until))
        with self.engine.connect() as conn:
            times = [t for t in (conn.execute(requested).scalar(), conn.execute(decided).scalar()) if t is not None]
        return max(times) if times else None

    def record_alert(self, service, window_end, kind, from_level, to_level):
        claim = (pg_insert(Alert).values(service=service, window_end=window_end, kind=kind, from_level=from_level,
                                         to_level=to_level)
                 .on_conflict_do_update(constraint="alerts_one_per_change", set_={"status": "pending"},
                                        where=Alert.status == "failed")       # a failed send may be retried
                 .returning(Alert.id))
        with self.engine.begin() as conn:
            return conn.execute(claim).scalar() is not None

    def alert_sent(self, service, window_end, kind, to_level, status, provider_id=None):
        with self.engine.begin() as conn:
            conn.execute(update(Alert).where(Alert.service == service, Alert.window_end == window_end,
                                             Alert.kind == kind, Alert.to_level.is_not_distinct_from(to_level))
                         .values(status=status, provider_id=provider_id))

    def finish_run(self, run_id, status, error=None):
        with self.engine.begin() as conn:
            conn.execute(update(Run).where(Run.run_id == run_id)
                         .values(status=status, error=error, finished_at=func.now()))
