from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from src.models.predict_service import PredictionOutput, predict_row


@dataclass
class AgentStep:
    agent: str
    status: str
    summary: str


class PredictionAgent:
    name = "Prediction Agent"

    def run(self, row: pd.Series) -> tuple[PredictionOutput, AgentStep]:
        result = predict_row(row)
        step = AgentStep(
            agent=self.name,
            status="complete",
            summary=(
                f"Returned churn probability {result.churn_probability:.1%} "
                f"({result.risk_band} risk) using {result.model_name}, "
                f"with {len(result.top_drivers)} SHAP drivers."
            ),
        )
        return result, step

    @staticmethod
    def to_dict(result: PredictionOutput) -> dict[str, Any]:
        return asdict(result)
