"""Neon through SQLAlchemy's ORM, the same pattern as the fraud repo's db.py: the tables are Python classes.

Two kinds of tables:
- the services' logs, which the services create, each in its own schema (fraud: its own ORM; tickets and
  recsys: their own SQL). One Neon database, four schemas: fraud, tickets, recsys, drift.
  The drift project adds a few columns to them (traffic, label_arrived_at, the ticket request metrics) and reads them.
- the new tables the drift project owns: tickets.ticket_labels, recsys.weekly_article_sales, recsys.purchases.

setup_database() makes Neon match these classes, and is safe to run twice:
create_all for missing tables, then every missing column, check constraint and index, read from the classes.
Roles and grants have no ORM form, so they are a few text() statements in grant_drift_job().
"""
import os
from datetime import date, datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Double,
    ForeignKey,
    Index,
    Integer,
    Float,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    create_engine,
    func,
    inspect,
    literal,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.schema import AddConstraint, CreateColumn

class Base(DeclarativeBase):
    """Every table class inherits from this; Base.metadata knows all of them."""


def traffic_column() -> Mapped[str]:
    return mapped_column(Text, server_default="live", nullable=False)


# ---------- the services' logs (created by the services; the drift project adds columns and reads) ----------

class FraudPrediction(Base):
    """fraud.prediction_log, written by the fraud API (its ORM class is fraud.api.db.PredictionLog)."""
    __tablename__ = "prediction_log"
    __table_args__ = (
        CheckConstraint("traffic IN ('live', 'replay')", name="prediction_log_traffic_valid"),
        Index("idx_prediction_log_traffic_time", "traffic", "txn_time"),
        {"schema": "fraud"},
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    model_version: Mapped[str] = mapped_column(Text)
    card_key: Mapped[str] = mapped_column(String(64))
    txn_time: Mapped[datetime] = mapped_column(DateTime)
    amt: Mapped[float] = mapped_column(Double)
    category: Mapped[str] = mapped_column(Text)
    features: Mapped[dict] = mapped_column(JSONB)              # the exact 9 model inputs
    score: Mapped[float] = mapped_column(Double)
    decision: Mapped[str] = mapped_column(Text)
    guardrail: Mapped[str | None] = mapped_column(Text)
    true_label: Mapped[int | None] = mapped_column(SmallInteger)
    traffic: Mapped[str] = traffic_column()
    label_arrived_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))   # point-in-time labels


class TicketPrediction(Base):
    """tickets.predictions, written by the ticket router (src/prediction_log.py). Never holds the ticket text."""
    __tablename__ = "predictions"
    __table_args__ = (
        CheckConstraint("traffic IN ('live', 'replay')", name="predictions_traffic_valid"),
        Index("idx_predictions_traffic_time", "traffic", "created_at"),
        {"schema": "tickets"},
    )

    request_id: Mapped[object] = mapped_column(Uuid, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    status: Mapped[int] = mapped_column(SmallInteger)
    text_sha256: Mapped[str | None] = mapped_column(String(64))
    text_len: Mapped[int] = mapped_column(Integer)             # len(raw text) = n_chars
    model: Mapped[str] = mapped_column(Text)
    model_sha256: Mapped[str] = mapped_column(String(12))
    decision: Mapped[str | None] = mapped_column(Text)
    team: Mapped[str | None] = mapped_column(Text)
    confidence: Mapped[float | None] = mapped_column(Double)
    reason: Mapped[str | None] = mapped_column(Text)
    latency_ms: Mapped[float] = mapped_column(Float)
    traffic: Mapped[str] = traffic_column()
    # Day 7 request metrics, computed in the router while the text is in memory (src/request_metrics.py)
    n_tokens: Mapped[int | None] = mapped_column(Integer)
    oov_rate: Mapped[float | None] = mapped_column(Double)
    n_placeholders: Mapped[int | None] = mapped_column(Integer)
    raw_has_xxxx: Mapped[bool | None] = mapped_column(Boolean)
    top2_margin: Mapped[float | None] = mapped_column(Double)


class ServedRecommendation(Base):
    """recsys.served_recommendations, written by the recommender API as role recsys_app (its owner).
    `source` = which list was served (personal / age_bucket / global); live vs replay is `traffic`."""
    __tablename__ = "served_recommendations"
    __table_args__ = (Index("idx_served_traffic_time", "traffic", "served_at"), {"schema": "recsys"})

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    served_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    customer_hash: Mapped[str] = mapped_column(Text)           # HMAC of the customer id, never the id
    source: Mapped[str] = mapped_column(Text)
    articles: Mapped[list[int]] = mapped_column(ARRAY(Integer))
    table_version: Mapped[str] = mapped_column(Text)
    lookup_ms: Mapped[float] = mapped_column(Float)
    traffic: Mapped[str] = traffic_column()


# ---------- the drift project's own tables ----------

class TicketLabel(Base):
    """The true team, known some days after the ticket (the spec's labels.delay_days)."""
    __tablename__ = "ticket_labels"
    __table_args__ = {"schema": "tickets"}

    request_id: Mapped[object] = mapped_column(Uuid, ForeignKey("tickets.predictions.request_id"), primary_key=True)
    true_team: Mapped[str] = mapped_column(Text)
    label_arrived_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class WeeklyArticleSales(Base):
    """The shop's sales feed, aggregated: every article's sales per week (all pop JS / overlap / dead slots need)."""
    __tablename__ = "weekly_article_sales"
    __table_args__ = (CheckConstraint("n > 0", name="weekly_article_sales_n_positive"), {"schema": "recsys"})

    week_start: Mapped[date] = mapped_column(Date, primary_key=True)
    article_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    n: Mapped[int] = mapped_column(Integer)


class Purchase(Base):
    """Individual purchases (the recsys labels), for a sample of customers only. customer_hash uses the served
    log's HMAC key, so the two tables join."""
    __tablename__ = "purchases"
    __table_args__ = (Index("idx_purchases_customer_day", "customer_hash", "t_dat"), {"schema": "recsys"})

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    customer_hash: Mapped[str] = mapped_column(Text)
    article_id: Mapped[int] = mapped_column(Integer)
    t_dat: Mapped[date] = mapped_column(Date)
    label_arrived_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


# ---------- the drift job's results (schema drift, written by the drift_job login; Day 12) ----------
# The dashboard and the emails read from here. Two unique constraints make a rerun safe: the same window updates its
# report instead of adding one, and the database itself refuses a second email for the same change.
# NULLS NOT DISTINCT: replay_kind is NULL for real runs, and Postgres normally treats two NULLs as different.

def _when(nullable=False) -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), nullable=nullable)


class Run(Base):
    """One row per job run."""
    __tablename__ = "runs"
    __table_args__ = (
        CheckConstraint("trigger IN ('cron', 'manual', 'backfill')", name="runs_trigger_valid"),
        CheckConstraint("status IN ('running', 'ok', 'partial', 'failed')", name="runs_status_valid"),
        {"schema": "drift"},
    )

    run_id: Mapped[int] = mapped_column(primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = _when(nullable=True)
    as_of: Mapped[datetime] = _when()
    trigger: Mapped[str] = mapped_column(Text)
    git_sha: Mapped[str | None] = mapped_column(Text)
    dry_run: Mapped[bool] = mapped_column(Boolean, server_default="true")   # sent no email: its levels never count
    status: Mapped[str] = mapped_column(Text, server_default="running")
    error: Mapped[str | None] = mapped_column(Text)


class Report(Base):
    """One row per service x window: the level the job decided, and why."""
    __tablename__ = "reports"
    __table_args__ = (
        UniqueConstraint("service", "window_end", "as_of", "replay_kind", name="reports_one_per_window",
                         postgresql_nulls_not_distinct=True),
        CheckConstraint("replay_kind IS NULL OR replay_kind IN ('notebook', 'log')", name="reports_replay_kind_valid"),
        Index("idx_reports_service_end", "service", "window_end"),
        {"schema": "drift"},
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("drift.runs.run_id"))
    service: Mapped[str] = mapped_column(Text)
    window_start: Mapped[datetime] = _when()
    window_end: Mapped[datetime] = _when()
    as_of: Mapped[datetime] = _when()
    level: Mapped[str] = mapped_column(Text)              # green / amber / red / insufficient data
    prev_level: Mapped[str | None] = mapped_column(Text)
    reasons: Mapped[list] = mapped_column(JSONB)
    replay_kind: Mapped[str | None] = mapped_column(Text)  # NULL = a real run; notebook / log = backfilled history
    report_url: Mapped[str | None] = mapped_column(Text)   # the Evidently page on GitHub Pages


class SignalValue(Base):
    """One row per service x window x signal: one simple SELECT draws a signal's line over time."""
    __tablename__ = "signal_values"
    __table_args__ = (UniqueConstraint("report_id", "signal", name="signal_values_one_per_report"), {"schema": "drift"})

    id: Mapped[int] = mapped_column(primary_key=True)
    report_id: Mapped[int] = mapped_column(ForeignKey("drift.reports.id", ondelete="CASCADE"))
    signal: Mapped[str] = mapped_column(Text)
    layer: Mapped[str] = mapped_column(Text)
    value: Mapped[float | None] = mapped_column(Double)
    amber: Mapped[float | None] = mapped_column(Double)
    red: Mapped[float | None] = mapped_column(Double)
    level: Mapped[str] = mapped_column(Text)
    reason: Mapped[str | None] = mapped_column(Text)
    n: Mapped[int | None] = mapped_column(Integer)           # rows in the window


class Alert(Base):
    """One row per email, or per retrain request (kind 'retrain', Day 13). The unique constraint is the duplicate
    guard: a second insert of the same change fails."""
    __tablename__ = "alerts"
    __table_args__ = (
        UniqueConstraint("service", "window_end", "to_level", "kind", name="alerts_one_per_change",
                         postgresql_nulls_not_distinct=True),
        CheckConstraint("kind IN ('change', 'digest', 'job_failure', 'retrain')", name="alerts_kind_valid_v2"),
        {"schema": "drift"},
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    service: Mapped[str] = mapped_column(Text)
    window_end: Mapped[datetime] = _when()
    kind: Mapped[str] = mapped_column(Text)
    from_level: Mapped[str | None] = mapped_column(Text)
    to_level: Mapped[str | None] = mapped_column(Text)
    sent_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    provider_id: Mapped[str | None] = mapped_column(Text)   # Resend's email id
    status: Mapped[str] = mapped_column(Text, server_default="pending")   # pending / sent / dry_run / failed


class ModelDecision(Base):
    """One row per champion-vs-challenger decision (Day 13). The dashboard shows it as the model history.
    A promotion updates its row (awaiting_approval -> promoted + who approved); a rollback is a new row."""
    __tablename__ = "model_decisions"
    __table_args__ = (
        CheckConstraint("decision IN ('rejected', 'awaiting_approval', 'promoted', 'rolled_back', 'error')",
                        name="model_decisions_decision_valid"),
        Index("idx_model_decisions_service_time", "service", "created_at"),
        {"schema": "drift"},
    )

    decision_id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    service: Mapped[str] = mapped_column(Text)
    model_name: Mapped[str] = mapped_column(Text)              # the MLflow registered model (fraud / fraud-drill)
    as_of: Mapped[datetime] = _when()
    trigger_report_id: Mapped[int | None] = mapped_column(ForeignKey("drift.reports.id"))   # NULL = started by hand
    champion_version: Mapped[str | None] = mapped_column(Text)
    challenger_version: Mapped[str | None] = mapped_column(Text)
    gate_commit: Mapped[str | None] = mapped_column(Text)     # the commit that wrote the gate (rule before numbers)
    metrics: Mapped[dict | None] = mapped_column(JSONB)
    gate_results: Mapped[list | None] = mapped_column(JSONB)
    decision: Mapped[str] = mapped_column(Text)
    reason: Mapped[str | None] = mapped_column(Text)          # the first failed rule, or the error
    approved_by: Mapped[str | None] = mapped_column(Text)
    approved_at: Mapped[datetime | None] = _when(nullable=True)


LOGS = [FraudPrediction, TicketPrediction, ServedRecommendation]
DRIFT_TABLES = [Run, Report, SignalValue, Alert, ModelDecision]
OWN_TABLES = [TicketLabel, WeeklyArticleSales, Purchase] + DRIFT_TABLES
SCHEMAS = ["fraud", "tickets", "recsys", "drift"]


# ---------- connecting ----------

def get_engine(url_var: str = "DATABASE_URL", url: str | None = None):
    """One engine per process: a pool of open connections to Neon (psycopg 3)."""
    try:                                                # local runs: .env at the repo root (never committed)
        from dotenv import load_dotenv                  # not in the job image: there the variables come from
        load_dotenv()                                   # the platform's settings, so a missing dotenv is fine
    except ImportError:
        pass
    url = url or os.environ.get(url_var)
    if not url:
        raise RuntimeError(f"{url_var} is not set (it lives in .env, never in code)")
    url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    return create_engine(url, pool_pre_ping=True)          # pre_ping: Neon sleeps idle connections


# ---------- making Neon match the classes (safe to run twice) ----------

def _owner(conn, table):
    return conn.execute(text("SELECT tableowner FROM pg_tables WHERE schemaname = :s AND tablename = :t"),
                        {"s": table.schema, "t": table.name}).scalar()


def setup_database(engine) -> list[str]:
    """Schemas, missing tables, then missing columns / check constraints / indexes of every class. Returns what changed."""
    changes = []
    with engine.begin() as conn:
        for schema in SCHEMAS:
            conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))

        # 1. Tables that don't exist yet (the drift project's own, or a log on a brand-new database)
        before = {(t.schema, t.name) for t in Base.metadata.sorted_tables
                  if inspect(conn).has_table(t.name, schema=t.schema)}
        Base.metadata.create_all(conn, tables=[m.__table__ for m in OWN_TABLES])
        changes += [f"created {t.schema}.{t.name}" for t in (m.__table__ for m in OWN_TABLES)
                    if (t.schema, t.name) not in before]

        # 2. Columns, check constraints and indexes the classes have and the database doesn't
        for model in LOGS + OWN_TABLES:
            table = model.__table__
            insp = inspect(conn)
            if not insp.has_table(table.name, schema=table.schema):
                continue                                  # a service creates its own log; nothing to extend yet
            owner = _owner(conn, table)
            me = conn.execute(text("SELECT current_user")).scalar()
            if owner != me:
                conn.execute(text(f'SET ROLE "{owner}"'))   # only a table's owner may ALTER it (recsys_app)
            existing = {c["name"] for c in insp.get_columns(table.name, schema=table.schema)}
            for column in table.columns:
                if column.name not in existing:
                    ddl = CreateColumn(column).compile(dialect=engine.dialect)
                    conn.execute(text(f'ALTER TABLE {table.schema}."{table.name}" ADD COLUMN {ddl}'))
                    changes.append(f"added {table.schema}.{table.name}.{column.name}")
            checks = {c["name"] for c in insp.get_check_constraints(table.name, schema=table.schema)}
            if model in OWN_TABLES:                       # our own tables: a renamed (= changed) check replaces the old
                defined = {c.name for c in table.constraints if isinstance(c, CheckConstraint)}
                for name in sorted(checks - defined):
                    conn.execute(text(f'ALTER TABLE {table.schema}."{table.name}" DROP CONSTRAINT "{name}"'))
                    changes.append(f"dropped check {name}")
            for constraint in table.constraints:
                if isinstance(constraint, CheckConstraint) and constraint.name not in checks:
                    conn.execute(AddConstraint(constraint))
                    changes.append(f"added check {constraint.name}")
            for index in table.indexes:
                index.create(conn, checkfirst=True)
            if owner != me:
                conn.execute(text("RESET ROLE"))
    return changes


def grant_drift_job(engine, password: str | None = None) -> None:
    """The drift job's login: SELECT on every log and label table, write only in schema drift.
    A password is set only when given (it comes from the caller and is never stored in code)."""
    with engine.begin() as conn:
        exists = conn.execute(text("SELECT 1 FROM pg_roles WHERE rolname = 'drift_job'")).scalar() is not None
        if password is not None:
            quoted = literal(password).compile(dialect=engine.dialect, compile_kwargs={"literal_binds": True})
            conn.execute(text(f"{'ALTER' if exists else 'CREATE'} ROLE drift_job WITH LOGIN PASSWORD {quoted}"))
        logs = ", ".join(f'{m.__table__.schema}."{m.__table__.name}"' for m in LOGS[:2])
        for statement in [
            "GRANT USAGE ON SCHEMA fraud, tickets, recsys TO drift_job",
            f"GRANT SELECT ON {logs} TO drift_job",
            "GRANT SELECT ON ALL TABLES IN SCHEMA tickets, recsys TO drift_job",
            "ALTER DEFAULT PRIVILEGES IN SCHEMA tickets, recsys GRANT SELECT ON TABLES TO drift_job",
            "GRANT recsys_app TO CURRENT_USER",              # the owner may act for the recsys app's role ...
            "ALTER DEFAULT PRIVILEGES FOR ROLE recsys_app IN SCHEMA recsys GRANT SELECT ON TABLES TO drift_job",
            "GRANT USAGE, CREATE ON SCHEMA drift TO drift_job",
            # The job's own results: read and write, never DROP (the owner keeps that)
            "GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA drift TO drift_job",
            "GRANT USAGE ON ALL SEQUENCES IN SCHEMA drift TO drift_job",
        ]:
            conn.execute(text(statement))
