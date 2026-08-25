from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from src.agents.orchestrator import OrchestratorAgent, PipelineResult, run_pipeline
from src.data.load_data import project_paths

ROOT = project_paths()["root"]
load_dotenv(ROOT / ".env")


def try_build_adk_sequential() -> dict[str, Any]:
    try:
        from google.adk.agents import LlmAgent, SequentialAgent
    except Exception as exc:
        return {
            "adk_available": False,
            "reason": f"google.adk import failed: {exc}",
            "fallback": "OrchestratorAgent ADK aligned runtime",
        }

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return {
            "adk_available": False,
            "reason": "No GEMINI_API_KEY or GOOGLE_API_KEY in environment",
            "fallback": "OrchestratorAgent ADK aligned runtime",
        }

    def predict_tool(customer_json: str) -> str:
        from src.models.predict_service import predict_row

        data = json.loads(customer_json)
        row = pd.Series(data)
        out = predict_row(row)
        return json.dumps(
            {
                "customer_id": out.customer_id,
                "churn_probability": out.churn_probability,
                "risk_band": out.risk_band,
                "top_drivers": out.top_drivers,
                "model_name": out.model_name,
            }
        )

    communication_agent = LlmAgent(
        name="communication_agent",
        model=os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest"),
        description="Writes grounded churn explanations and retention offers.",
        instruction=(
            "You are a telecom retention specialist. "
            "Use only the prediction JSON and customer attributes provided. "
            "Return EXPLANATION and OFFER sections."
        ),
    )

    return {
        "adk_available": True,
        "agents": ["prediction_tool", "communication_agent", "sequential_orchestrator"],
        "communication_agent": communication_agent,
        "predict_tool": predict_tool,
        "note": (
            "Google ADK is installed. Live dashboard uses OrchestratorAgent which implements "
            "the same Prediction then Communication sequence with SHAP tools and Gemini."
        ),
    }


def run_customer_pipeline(row: pd.Series) -> PipelineResult:
    return run_pipeline(row)


def architecture_status() -> str:
    info = try_build_adk_sequential()
    orch = OrchestratorAgent()
    lines = [
        "Agentic architecture status",
        f"ADK package available: {info.get('adk_available')}",
        f"Runtime orchestrator: {orch.name}",
        "Agents: Prediction Agent, Communication Agent, Orchestrator Agent",
    ]
    if info.get("reason"):
        lines.append(f"Detail: {info['reason']}")
    if info.get("note"):
        lines.append(info["note"])
    return "\n".join(lines)
