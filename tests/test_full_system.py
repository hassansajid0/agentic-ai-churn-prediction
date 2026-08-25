from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.load_data import load_raw_dataset
from src.models.predict_service import artefacts_ready


def test_dataset_shape():
    df = load_raw_dataset()
    assert len(df) == 7043


@pytest.mark.skipif(not artefacts_ready(), reason="Train model first")
def test_live_pipeline():
    from src.agents.orchestrator import run_pipeline

    df = load_raw_dataset()
    row = df.iloc[0]
    result = run_pipeline(row)
    assert result.customer_id == row["customerID"]
    assert 0.0 <= result.churn_probability <= 1.0
    assert result.risk_band in {"Low", "Medium", "High"}
    assert len(result.explanation) > 10
    assert len(result.retention_offer) > 10
    assert len(result.steps) >= 3
    assert result.mode in {"live", "error"}


@pytest.mark.skipif(not artefacts_ready(), reason="Train model first")
def test_prediction_service():
    from src.models.predict_service import predict_row

    df = load_raw_dataset()
    out = predict_row(df.iloc[10])
    assert out.model_name
    assert len(out.top_drivers) >= 1
