"""Shared paths and adapters built on the fixture data (no real data, no network)."""
from pathlib import Path

import pandas as pd
import pytest

from drift.adapters import FraudAdapter, ParquetSource, RecsysAdapter, TicketsAdapter
from drift.spec.loader import load_spec

FIX = Path(__file__).resolve().parent / "fixtures"
SPECS = FIX / "specs"
PROFILES = FIX / "profiles"
FRAUD_TIMES = {"predictions": "trans_date_trans_time", "labels": "trans_date_trans_time"}
LABELS = {"labels": "label_arrived_at"}
JAN_2021 = (pd.Timestamp("2021-01-01"), pd.Timestamp("2021-02-01"))


@pytest.fixture
def fraud_spec():
    return load_spec(SPECS / "valid_fraud.yaml")


def fraud_adapter(folder, spec):
    return FraudAdapter(ParquetSource(FIX / folder, FRAUD_TIMES, LABELS), PROFILES, contracts=spec["data_contracts"])


@pytest.fixture
def tickets_adapter():
    spec = load_spec(SPECS / "valid_tickets.yaml")
    source = ParquetSource(FIX / "tickets", {"log": "month", "labels": "month"}, LABELS)
    return TicketsAdapter(source, PROFILES, contracts=spec["data_contracts"], pool_months=3), spec


@pytest.fixture
def recsys_adapter():
    spec = load_spec(SPECS / "valid_recsys.yaml")
    adapter = RecsysAdapter(ParquetSource(FIX / "recsys", {"transactions": "t_dat"}), ParquetSource(FIX / "recsys", {}),
                            PROFILES)
    return adapter, spec
