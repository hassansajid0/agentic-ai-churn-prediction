from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.mock_pipeline import run_mock_pipeline
from src.data.load_data import basic_profile, load_raw_dataset


def test_dataset_loads_and_has_expected_shape():
    df = load_raw_dataset()
    assert len(df) == 7043
    assert "customerID" in df.columns
    assert "Churn" in df.columns
    assert "ChurnBinary" in df.columns
    assert df["ChurnBinary"].isin([0, 1]).all()


def test_churn_rate_near_expected():
    profile = basic_profile(load_raw_dataset())
    assert 0.20 <= profile["churn_rate"] <= 0.35


def test_mock_pipeline_returns_required_fields():
    df = load_raw_dataset()
    row = df.iloc[0]
    result = run_mock_pipeline(row)
    assert result.customer_id == row["customerID"]
    assert 0.0 <= result.churn_probability <= 1.0
    assert result.risk_band in {"Low", "Medium", "High"}
    assert len(result.top_drivers) >= 1
    assert len(result.explanation) > 20
    assert len(result.retention_offer) > 20
    assert len(result.steps) >= 3
    assert result.mode == "mock"


def test_total_charges_coerced_numeric():
    df = load_raw_dataset()
    assert str(df["TotalCharges"].dtype).startswith("float")
