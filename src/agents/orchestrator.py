from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from src.agents.communication_agent import CommunicationAgent, CommunicationOutput
from src.agents.prediction_agent import AgentStep, PredictionAgent
from src.models.predict_service import PredictionOutput, artefacts_ready


@dataclass
class PipelineResult:
    customer_id: str
    churn_probability: float
    risk_band: str
    top_drivers: list[dict[str, Any]]
    explanation: str
    retention_offer: str
    steps: list[AgentStep]
    mode: str = "live"
    model_name: str = ""
    latency_seconds: float = 0.0
    prediction_mode: str = "live"
    communication_mode: str = "live"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


class OrchestratorAgent:
    name = "Orchestrator Agent"

    def __init__(self) -> None:
        self.prediction_agent = PredictionAgent()
        self.communication_agent = CommunicationAgent()

    def run(self, row: pd.Series) -> PipelineResult:
        t0 = time.perf_counter()
        steps: list[AgentStep] = []
        customer_id = str(row.get("customerID", "unknown"))

        steps.append(
            AgentStep(
                agent=self.name,
                status="started",
                summary=f"Received lookup for customer {customer_id}. Sequencing Prediction then Communication.",
            )
        )

        if not artefacts_ready():
            steps.append(
                AgentStep(
                    agent=self.name,
                    status="error",
                    summary="Model artefacts missing. Run python src/models/train.py first.",
                )
            )
            latency = time.perf_counter() - t0
            return PipelineResult(
                customer_id=customer_id,
                churn_probability=0.0,
                risk_band="Low",
                top_drivers=[],
                explanation="Model artefacts are not available. Train the model before live lookup.",
                retention_offer="Unavailable until training completes.",
                steps=steps,
                mode="error",
                latency_seconds=round(latency, 4),
            )

        try:
            pred, pred_step = self.prediction_agent.run(row)
            steps.append(pred_step)
        except Exception as exc:
            steps.append(
                AgentStep(
                    agent="Prediction Agent",
                    status="error",
                    summary=f"Prediction failed: {type(exc).__name__}: {exc}",
                )
            )
            latency = time.perf_counter() - t0
            return PipelineResult(
                customer_id=customer_id,
                churn_probability=0.0,
                risk_band="Low",
                top_drivers=[],
                explanation=f"Prediction failed: {exc}",
                retention_offer="Unavailable due to prediction error.",
                steps=steps,
                mode="error",
                latency_seconds=round(latency, 4),
            )

        comm, comm_step = self.communication_agent.run(row, pred)
        steps.append(comm_step)

        steps.append(
            AgentStep(
                agent=self.name,
                status="complete",
                summary="Assembled structured response for dashboard (score, explanation, and action).",
            )
        )
        latency = time.perf_counter() - t0
        return PipelineResult(
            customer_id=pred.customer_id,
            churn_probability=pred.churn_probability,
            risk_band=pred.risk_band,
            top_drivers=pred.top_drivers,
            explanation=comm.explanation,
            retention_offer=comm.retention_offer,
            steps=steps,
            mode="live",
            model_name=pred.model_name,
            latency_seconds=round(latency, 4),
            prediction_mode=pred.mode,
            communication_mode=comm.mode,
        )


def run_pipeline(row: pd.Series) -> PipelineResult:
    return OrchestratorAgent().run(row)
