# Importing the adapters registers them in ADAPTERS
from drift.adapters.base import ADAPTERS, NeonSource, ParquetSource, ServiceAdapter, register
from drift.adapters.fraud import FraudAdapter
from drift.adapters.recsys import RecsysAdapter
from drift.adapters.tickets import TicketsAdapter
