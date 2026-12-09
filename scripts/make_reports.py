"""Evidently HTML reports for one job run, for people to read. Alerts never come from here: they come from the profiles.

Evidently compares raw rows, and the job deliberately keeps only profiles, so the report gets a small sample:
  fraud    5,000 reference rows of the 9 model inputs (profiles/samples/, no card numbers)
  tickets  the logged request metrics of the 2 months before the window (the rolling reference; no text exists)
  recsys   sales per article in the week the lists were built on vs the window's week

Writes site/reports/<service>/<window_end>.html (+ "-replay" for backfilled logs), keeps the newest 12 per service,
rewrites site/index.html, and stores each page's URL in drift.reports.report_url.

    python scripts/make_reports.py                 # the latest run
    python scripts/make_reports.py --run-id 60
"""
import argparse
import html
import os
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from sqlalchemy import select, update

from drift.adapters import NeonSource
from drift.adapters import fraud, recsys, tickets
from drift.db import Report as ReportRow
from drift.db import Run, get_engine

ROOT = Path(__file__).resolve().parents[1]
TICKET_COLUMNS = ["pred", "conf", "text_len", "oov_rate", "n_placeholders", "top2_margin"]
WEEK = pd.Timedelta(days=7)


def naive(t):
    return pd.Timestamp(t).tz_convert("UTC").tz_localize(None)


def frames(engine, service, start, end, traffic):
    """(reference, current) samples for one window, or None when the window has no rows."""
    if service == "fraud":
        current = NeonSource(engine, fraud.NEON_TABLES, traffic).read("predictions", start, end)[fraud.FEATURES]
        reference = pd.read_parquet(ROOT / "profiles/samples/fraud_reference_sample.parquet")
        reference["category"] = reference["category"].astype(str)
    elif service == "tickets":
        source = NeonSource(engine, tickets.NEON_TABLES, traffic)
        current = source.read("log", start, end)[TICKET_COLUMNS]
        reference = source.read("log", start - pd.DateOffset(months=2), start)[TICKET_COLUMNS]
    elif service == "recsys":
        source = NeonSource(engine, recsys.NEON_TABLES, traffic)
        per_article = lambda w: w.rename(columns={"n": "sales_per_article"})[["sales_per_article"]]  # noqa: E731
        current = per_article(source.read("transactions", start, end))
        reference = per_article(source.read("transactions", start - WEEK, start))
    else:
        return None
    if current.empty or reference.empty:
        return None
    return reference.reset_index(drop=True), current.reset_index(drop=True)


def write_index(site):
    """site/index.html: every report on the site, newest first, per service."""
    parts = ["<!doctype html><meta charset=utf-8><title>Drift reports</title>",
             "<body style='font-family:Arial,sans-serif;max-width:720px;margin:24px auto;padding:0 16px'>",
             "<h1>Drift reports</h1><p>Evidently pages for people to read. Alerts come from the drift job's profiles, "
             "not from these pages.</p>"]
    for folder in sorted((site / "reports").glob("*")):
        pages = sorted(folder.glob("*.html"), reverse=True)
        items = "".join(f"<li><a href='reports/{folder.name}/{p.name}'>{html.escape(p.stem)}</a></li>" for p in pages)
        parts.append(f"<h2>{html.escape(folder.name)}</h2><ul>{items}</ul>")
    (site / "index.html").write_text("".join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", type=int, default=None, help="default: the latest run")
    parser.add_argument("--site", default="site")
    parser.add_argument("--keep", type=int, default=12, help="newest reports kept per service")
    args = parser.parse_args()

    engine = get_engine("DRIFT_JOB_URL")
    pages_url = os.environ.get("PAGES_URL", "").rstrip("/")
    site = Path(args.site)
    with engine.connect() as conn:
        run_id = args.run_id or conn.execute(select(Run.run_id).order_by(Run.run_id.desc()).limit(1)).scalar()
        rows = conn.execute(select(ReportRow.__table__).where(ReportRow.run_id == run_id)).all()

    for row in rows:
        if row.replay_kind == "notebook":
            continue                                   # notebook history: its data isn't in the logs
        start, end = naive(row.window_start), naive(row.window_end)
        data = frames(engine, row.service, start, end, "replay" if row.replay_kind == "log" else "live")
        if data is None:
            print(f"{row.service} {end.date()}: no rows in the window, no report")
            continue
        reference, current = data
        name = f"{end:%Y-%m-%d}{'-replay' if row.replay_kind == 'log' else ''}.html"
        folder = site / "reports" / row.service
        folder.mkdir(parents=True, exist_ok=True)
        Report([DataDriftPreset()]).run(current_data=current, reference_data=reference).save_html(str(folder / name))
        print(f"{row.service} {end.date()}: {len(current):,} rows vs {len(reference):,} -> {folder / name}")
        if pages_url:
            with engine.begin() as conn:
                conn.execute(update(ReportRow).where(ReportRow.id == row.id)
                             .values(report_url=f"{pages_url}/reports/{row.service}/{name}"))

    # Size control: each page is ~4 MB; keep the newest per service (the publish step replaces the branch)
    for folder in (site / "reports").glob("*") if (site / "reports").exists() else []:
        for old in sorted(folder.glob("*.html"), reverse=True)[args.keep:]:
            old.unlink()
    site.mkdir(exist_ok=True)
    write_index(site)


if __name__ == "__main__":
    main()
