"""The weekly drift job from the command line (GitHub Actions runs this).

    python -m drift.run --as-of 2026-12-09 --services fraud,tickets            # dry run: computes, saves, emails nobody
    python -m drift.run --no-dry-run --trigger cron                            # the scheduled run: real emails

Environment (GitHub secrets; locally .env): DRIFT_JOB_URL (the drift_job login, never the owner), FRAUD_URL,
TICKETS_URL, RECSYS_URL, RESEND_API_KEY, ALERT_FROM, ALERT_TO, PAGES_URL (Evidently reports), DASHBOARD_URL.
DRIFT_FIRE_DRILL=red / green registers a fixture service that is forced red (amt x 1.3) or normal (Subtask 9).
"""
import argparse
import logging
import os
from pathlib import Path

import pandas as pd

from drift.adapters import FraudAdapter, NeonSource, ParquetSource, RecsysAdapter, TicketsAdapter
from drift.adapters import fraud, recsys, tickets
from drift.components.drift_job import run, service_status
from drift.components.notify import ResendNotifier
from drift.components.store import NeonStore
from drift.db import get_engine
from drift.spec.loader import load_spec

SERVICES = ["fraud", "tickets", "recsys"]


def neon_adapters(engine, specs, profiles, traffic="live", recsys_rolling=False):
    """The production adapters: every service read from Neon through its fixed allow-list of ORM queries."""
    made = {}
    if "fraud" in specs:
        made["fraud"] = FraudAdapter(NeonSource(engine, fraud.NEON_TABLES, traffic), profiles,
                                     contracts=specs["fraud"]["data_contracts"])
    if "tickets" in specs:
        made["tickets"] = TicketsAdapter(NeonSource(engine, tickets.NEON_TABLES, traffic), profiles,
                                         contracts=specs["tickets"]["data_contracts"],
                                         period_days=specs["tickets"]["windows"]["length_days"])
    if "recsys" in specs:
        made["recsys"] = RecsysAdapter(NeonSource(engine, recsys.NEON_TABLES, traffic), None, profiles,
                                       lift_column="lift", profile_file="recsys_served_table.json",
                                       rolling=recsys_rolling)
    return made


def fire_drill(root, state):
    """A fixture service (no network, no real model): 'red' = the amt x 1.3 fixture, 'green' = the normal one."""
    spec = load_spec(root / "tests/fixtures/specs/valid_fraud.yaml")
    spec["service"] = "fire_drill"
    spec["windows"]["length_days"] = 31
    folder = "fraud_shift" if state == "red" else "fraud"
    source = ParquetSource(root / "tests/fixtures" / folder, {"predictions": "trans_date_trans_time",
                                                             "labels": "trans_date_trans_time"},
                           {"labels": "label_arrived_at"})
    return spec, FraudAdapter(source, root / "tests/fixtures/profiles", contracts=spec["data_contracts"])


def links_for(service, window_end):
    pages, dashboard = os.environ.get("PAGES_URL"), os.environ.get("DASHBOARD_URL")
    return {"Evidently report": f"{pages.rstrip('/')}/reports/{service}/{window_end:%Y-%m-%d}.html" if pages else None,
            "Dashboard": dashboard}


def main():
    parser = argparse.ArgumentParser(description="Weekly drift job")
    parser.add_argument("--as-of", default=None, help="YYYY-MM-DD (default: today, UTC)")
    parser.add_argument("--services", default="", help="comma list (default: all)")
    parser.add_argument("--dry-run", action=argparse.BooleanOptionalAction, default=True,
                        help="--no-dry-run sends real emails")
    parser.add_argument("--trigger", default="manual", choices=["cron", "manual"])
    parser.add_argument("--root", default=".", help="the repo folder (config/, profiles/)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    root = Path(args.root)
    as_of = pd.Timestamp(args.as_of) if args.as_of else pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    wanted = [s.strip() for s in args.services.split(",") if s.strip()] or SERVICES
    engine = get_engine("DRIFT_JOB_URL")
    specs = {s: load_spec(root / f"config/monitoring_spec_{s}.yaml") for s in wanted if s in SERVICES}
    adapters = neon_adapters(engine, specs, root / "profiles")
    if os.environ.get("DRIFT_FIRE_DRILL") in ("red", "green"):
        specs["fire_drill"], adapters["fire_drill"] = fire_drill(root, os.environ["DRIFT_FIRE_DRILL"])

    api_key = os.environ.get("RESEND_API_KEY") or os.environ.get("RESEND_API")      # .env uses the short name
    notifier = ResendNotifier(api_key, os.environ.get("ALERT_FROM"),
                              os.environ.get("ALERT_TO"), dry_run=args.dry_run)
    if not args.dry_run and not all([notifier.api_key, notifier.sender, notifier.to]):
        raise SystemExit("--no-dry-run needs RESEND_API_KEY, ALERT_FROM and ALERT_TO")
    statuses = run(specs, adapters, NeonStore(engine), notifier, as_of, trigger=args.trigger, dry_run=args.dry_run,
                   statuses_from=service_status, links_for=links_for, digest=args.trigger == "cron")
    print({k: v for k, v in statuses.items()})
    if any(v != "ok" for v in statuses.values()):
        raise SystemExit(1)                            # the workflow run shows red too


if __name__ == "__main__":
    main()
