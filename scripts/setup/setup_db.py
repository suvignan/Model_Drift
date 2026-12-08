"""Make Neon match the ORM classes in src/drift/db.py, and set up the read-only drift_job login. Safe to run twice.

The first run creates the role with a random password and saves DRIFT_JOB_URL in .env; no secret is printed.
    python scripts/setup/setup_db.py
"""
from pathlib import Path
import os
import secrets
from urllib.parse import quote, urlsplit, urlunsplit

from drift.db import get_engine

ROOT = Path(__file__).resolve().parents[2]
from drift.db import grant_drift_job, setup_database


def with_login(url, user, password):
    """The same database URL (same host and settings), logging in as another user."""
    parts = urlsplit(url)
    host = parts.netloc.split("@")[-1]
    return urlunsplit((parts.scheme, f"{quote(user)}:{quote(password)}@{host}", parts.path, parts.query, ""))


owner = get_engine()
changes = setup_database(owner)
print("schema changes:", changes if changes else "none (already matches the classes)")

password = None
if not os.environ.get("DRIFT_JOB_URL"):
    password = secrets.token_urlsafe(24)
    with open(ROOT / ".env", "a", encoding="utf-8") as f:
        f.write(f"\nDRIFT_JOB_URL={with_login(os.environ['DATABASE_URL'], 'drift_job', password)}\n")
grant_drift_job(owner, password)
print("drift_job:", "created, DRIFT_JOB_URL written to .env" if password else "grants refreshed (login unchanged)")
