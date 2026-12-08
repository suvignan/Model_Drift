"""The 4 methods the drift job uses to talk to any service, and where the data comes from."""
from pathlib import Path
from typing import Protocol

import pandas as pd


class ServiceAdapter(Protocol):
    name: str

    def load_window(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame: ...

    def load_labels(self, start: pd.Timestamp, end: pd.Timestamp, as_of: pd.Timestamp) -> pd.DataFrame | None: ...
    #   Only labels that had ARRIVED by as_of (point-in-time): the job never uses a label it couldn't have had.

    def profiles(self) -> dict[str, dict]: ...

    def custom_signal(self, sig: dict, window: pd.DataFrame) -> float | dict | None: ...
    #   Service-specific signals. Return None = "not mine, use the generic metric".
    #   May return {"value": x, "last_year": y, "n_ref": n} when a signal needs more than its value.
    #   Optional 5th method: contracts(window) -> bool (data contracts, checked before any drift).


ADAPTERS: dict[str, type] = {}


def register(cls):
    ADAPTERS[cls.name] = cls
    return cls


def as_utc(t):
    """Compare times safely: naive times are taken as UTC."""
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


class ParquetSource:
    """Logical tables from parquet files ({table}.parquet in folder) or from in-memory frames.

    time_cols:  {table: event-time column}; a table without one is read whole.
    label_cols: {table: label-arrival column}; with as_of, such a table only returns rows whose label
                had arrived by as_of. The SAME rule as NeonSource, so tests without a database check it.
    """

    def __init__(self, folder=None, time_cols=None, label_cols=None, frames=None):
        self.folder = Path(folder) if folder is not None else None
        self.time_cols = time_cols or {}
        self.label_cols = label_cols or {}
        self.frames = frames or {}

    def read(self, table, start=None, end=None, as_of=None) -> pd.DataFrame:
        df = self.frames[table] if table in self.frames else pd.read_parquet(self.folder / f"{table}.parquet")
        keep = pd.Series(True, index=df.index)
        if table in self.time_cols and start is not None:
            times = pd.to_datetime(df[self.time_cols[table]])          # "2025-05" -> 2025-05-01
            keep &= (times >= start) & (times < end)
        if table in self.label_cols and as_of is not None:
            arrived = pd.to_datetime(df[self.label_cols[table]], utc=True)
            keep &= arrived <= as_utc(as_of)
        return df[keep.to_numpy()].reset_index(drop=True)


class NeonSource:
    """The same read() over Neon, through SQLAlchemy. Each adapter gives a FIXED allow-list of ORM queries:

        {table: {"select": select(...) built from the classes in drift.db, filtering traffic == bindparam("traffic"),
                 "time": column, "label_arrived": column or None}}

    Every value (times, as_of, traffic) is a bound parameter; nothing is formatted into SQL text.
    traffic: 'live' by default; replays are read only when asked for explicitly.
    """

    def __init__(self, engine, tables, traffic="live"):
        self.engine = engine                   # drift.db.get_engine("DRIFT_JOB_URL"): the read-only login
        self.tables = tables
        self.traffic = traffic

    def read(self, table, start=None, end=None, as_of=None) -> pd.DataFrame:
        from sqlalchemy import select

        q = self.tables[table]                 # KeyError for anything not on the allow-list
        rows = q["select"].subquery()
        stmt = select(rows)
        if q.get("time") and start is not None:
            time = rows.c[q["time"]]
            stmt = stmt.where(time >= pd.Timestamp(start).to_pydatetime(), time < pd.Timestamp(end).to_pydatetime())
        if q.get("label_arrived") and as_of is not None:
            stmt = stmt.where(rows.c[q["label_arrived"]] <= as_utc(as_of).to_pydatetime())
        with self.engine.connect() as conn:
            return pd.read_sql(stmt, conn, params={"traffic": self.traffic})
