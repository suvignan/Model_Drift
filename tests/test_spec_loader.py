from pathlib import Path

import pytest

from drift.spec.loader import load_spec
from tests.conftest import SPECS

CONFIG = Path(__file__).resolve().parents[1] / "config"


@pytest.mark.parametrize("path", sorted(SPECS.glob("broken_*.yaml")), ids=lambda p: p.stem)
def test_broken_spec_is_refused(path):
    with pytest.raises(ValueError):
        load_spec(path)


@pytest.mark.parametrize("path", sorted(SPECS.glob("valid_*.yaml")) + sorted(CONFIG.glob("monitoring_spec_*.yaml")),
                         ids=lambda p: p.stem)
def test_valid_spec_loads(path):
    assert load_spec(path)["signals"]


def test_missing_model_feature_is_refused():
    with pytest.raises(ValueError, match="merchant"):
        load_spec(SPECS / "valid_fraud.yaml", model_features=["amt", "merchant"])
