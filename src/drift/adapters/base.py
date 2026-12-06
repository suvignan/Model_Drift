"""The 4 methods the drift job uses to talk to any service, and where the data comes from."""
from pathlib import Path
from typing import Protocol

import pandas as pd


class ServiceAdapter(Protocol):
    name: str

    def load_window(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame: ...

    def load_labels(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame | None: ...

    def profiles(self) -> dict[str, dict]: ...

    def custom_signal(self, sig: dict, window: pd.DataFrame) -> float | dict | None: ...
    #   Service-specific signals. Return None = "not mine, use the generic metric".
    #   May return {"value": x, "last_year": y, "n_ref": n} when a signal needs more than its value.
    #   Optional 5th method: contracts(window) -> bool (data contracts, checked before any drift).


ADAPTERS: dict[str, type] = {}


def register(cls):
    ADAPTERS[cls.name] = cls
    return cls


class ParquetSource:
    """Today: the files the notebooks saved. Day 11: NeonSource, same read(), SQL instead of files."""

    def __init__(self, folder, time_cols):
        self.folder = Path(folder)
        self.time_cols = time_cols            # {table: its time column}; a table without one is read whole

    def read(self, table, start=None, end=None) -> pd.DataFrame:
        df = pd.read_parquet(self.folder / f"{table}.parquet")
        if table not in self.time_cols or start is None:
            return df
        times = pd.to_datetime(df[self.time_cols[table]])   # "2025-05" -> 2025-05-01
        keep = (times >= start) & (times < end)
        return df[keep.to_numpy()].reset_index(drop=True)
