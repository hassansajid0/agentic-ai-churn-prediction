from __future__ import annotations

from typing import Any

from src.agents.orchestrator import OrchestratorAgent, PipelineResult


def build_agent_system() -> dict[str, Any]:
    orchestrator = OrchestratorAgent()
    return {
        "framework": "ADK aligned multi agent orchestration",
        "agents": [
            "Prediction Agent (ML model + SHAP tools)",
            "Communication Agent (Gemini grounded generation)",
            "Orchestrator Agent (sequence, errors, assemble response)",
        ],
        "orchestrator": orchestrator,
        "note": (
            "Agents follow the approved three agent ADK style architecture. "
            "Prediction wraps non LLM tools; Communication uses Gemini; "
            "Orchestrator coordinates the workflow for the dashboard."
        ),
    }


def describe_architecture() -> str:
    info = build_agent_system()
    lines = [info["framework"], info["note"], "Agents:"]
    lines.extend(f"- {a}" for a in info["agents"])
    return "\n".join(lines)
