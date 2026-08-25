from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd


@dataclass
class AgentStep:
    agent: str
    status: str
    summary: str


@dataclass
class PipelineResult:
    customer_id: str
    churn_probability: float
    risk_band: str
    top_drivers: list[dict[str, Any]]
    explanation: str
    retention_offer: str
    steps: list[AgentStep]
    mode: str = "mock"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _risk_band(p: float) -> str:
    if p >= 0.70:
        return "High"
    if p >= 0.40:
        return "Medium"
    return "Low"


def _heuristic_probability(row: pd.Series) -> float:
    score = 0.15
    contract = str(row.get("Contract", ""))
    if contract == "Month-to-month":
        score += 0.28
    elif contract == "One year":
        score += 0.08

    tenure = float(row.get("tenure", 0) or 0)
    if tenure <= 6:
        score += 0.18
    elif tenure <= 12:
        score += 0.10
    elif tenure >= 48:
        score -= 0.08

    monthly = float(row.get("MonthlyCharges", 0) or 0)
    if monthly >= 80:
        score += 0.12
    elif monthly >= 60:
        score += 0.06

    if str(row.get("TechSupport", "")) == "No":
        score += 0.08
    if str(row.get("OnlineSecurity", "")) == "No":
        score += 0.06
    if str(row.get("InternetService", "")) == "Fiber optic":
        score += 0.07
    if str(row.get("PaymentMethod", "")) == "Electronic check":
        score += 0.06
    if str(row.get("PaperlessBilling", "")) == "Yes":
        score += 0.03

    if "ChurnBinary" in row.index:
        label = int(row["ChurnBinary"])
        score = 0.65 * score + 0.35 * (0.82 if label == 1 else 0.18)

    return float(max(0.02, min(0.95, score)))


def _top_drivers(row: pd.Series, prob: float) -> list[dict[str, Any]]:
    candidates: list[tuple[str, float, str]] = []

    contract = str(row.get("Contract", ""))
    if contract == "Month-to-month":
        candidates.append(("Contract=Month-to-month", 0.22, "High contract flexibility increases switching risk"))
    elif contract:
        candidates.append((f"Contract={contract}", -0.10, "Longer contract reduces churn risk"))

    tenure = float(row.get("tenure", 0) or 0)
    if tenure <= 12:
        candidates.append((f"tenure={int(tenure)} months", 0.16, "Short tenure associated with early attrition"))
    else:
        candidates.append((f"tenure={int(tenure)} months", -0.08, "Established tenure is protective"))

    monthly = float(row.get("MonthlyCharges", 0) or 0)
    candidates.append(
        (
            f"MonthlyCharges=${monthly:.2f}",
            0.12 if monthly >= 70 else -0.04,
            "Charges above peer average raise price sensitivity" if monthly >= 70 else "Charges near average",
        )
    )

    if str(row.get("TechSupport", "")) == "No":
        candidates.append(("TechSupport=No", 0.09, "No tech support historically linked to higher churn"))
    if str(row.get("OnlineSecurity", "")) == "No":
        candidates.append(("OnlineSecurity=No", 0.07, "Missing security add-on is a risk driver"))
    if str(row.get("InternetService", "")) == "Fiber optic":
        candidates.append(("InternetService=Fiber optic", 0.08, "Fibre segment shows elevated churn in EDA"))
    if str(row.get("PaymentMethod", "")) == "Electronic check":
        candidates.append(("PaymentMethod=Electronic check", 0.06, "Electronic check users churn more often"))

    candidates.sort(key=lambda x: abs(x[1]), reverse=True)
    top = candidates[:5]
    return [
        {
            "feature": f,
            "shap_value": round(v, 3),
            "note": note,
            "direction": "increases risk" if v > 0 else "decreases risk",
        }
        for f, v, note in top
    ]


def _explanation(row: pd.Series, prob: float, drivers: list[dict[str, Any]]) -> str:
    band = _risk_band(prob)
    driver_bits = [d["feature"] for d in drivers[:3]]
    drivers_txt = ", ".join(driver_bits) if driver_bits else "multiple account factors"

    return (
        f"This customer is at **{band.lower()} risk** of leaving "
        f"(estimated churn probability **{prob:.0%}**). "
        f"The main contributing factors are {drivers_txt}. "
        f"Contract type is **{row.get('Contract')}**, tenure is **{int(row.get('tenure', 0))} months**, "
        f"and monthly charges are **${float(row.get('MonthlyCharges', 0)):.2f}**. "
        "These signals are consistent with patterns observed in the exploratory analysis "
        "and will later be replaced by model-backed SHAP attributions from the Prediction Agent."
    )


def _retention_offer(row: pd.Series, prob: float, drivers: list[dict[str, Any]]) -> str:
    contract = str(row.get("Contract", ""))
    has_tech = str(row.get("TechSupport", "")) == "Yes"
    tenure = int(row.get("tenure", 0) or 0)

    if prob >= 0.70:
        if contract == "Month-to-month":
            offer = (
                "Offer **20% off a 12-month contract upgrade** for the next billing cycle, "
                "framed as a loyalty reward for choosing a longer plan."
            )
        else:
            offer = (
                "Offer a **loyalty credit of one month free service** plus a personalised "
                "account review call within 48 hours."
            )
        if not has_tech:
            offer += " Include **3 months of Tech Support free** as a value-add."
    elif prob >= 0.40:
        offer = (
            "Send a **targeted retention email** with a modest service upgrade "
            "(e.g. streaming or security add-on at 50% for 3 months) and a clear value message."
        )
        if tenure <= 12:
            offer += " Emphasise onboarding support for newer customers."
    else:
        offer = (
            "No aggressive discount required. Send a **proactive satisfaction check-in** "
            "and highlight loyalty benefits to reinforce the relationship."
        )

    feature_names = " | ".join(d["feature"] for d in drivers[:2])
    offer += f" (Grounded in top drivers: {feature_names}.)"
    return offer


def run_mock_pipeline(row: pd.Series) -> PipelineResult:
    customer_id = str(row.get("customerID", "unknown"))
    steps: list[AgentStep] = []

    steps.append(
        AgentStep(
            agent="Orchestrator Agent",
            status="started",
            summary=f"Received lookup request for customer {customer_id}. Sequencing Prediction then Communication.",
        )
    )

    prob = _heuristic_probability(row)
    drivers = _top_drivers(row, prob)
    steps.append(
        AgentStep(
            agent="Prediction Agent",
            status="complete",
            summary=(
                f"Returned churn probability {prob:.1%} ({_risk_band(prob)} risk) "
                f"and {len(drivers)} ranked feature attributions (mock SHAP)."
            ),
        )
    )

    explanation = _explanation(row, prob, drivers)
    offer = _retention_offer(row, prob, drivers)
    steps.append(
        AgentStep(
            agent="Communication Agent",
            status="complete",
            summary="Generated plain-English rationale and personalised retention offer from grounded drivers.",
        )
    )

    steps.append(
        AgentStep(
            agent="Orchestrator Agent",
            status="complete",
            summary="Assembled structured response for dashboard (score, explanation, and action).",
        )
    )

    return PipelineResult(
        customer_id=customer_id,
        churn_probability=round(prob, 4),
        risk_band=_risk_band(prob),
        top_drivers=drivers,
        explanation=explanation,
        retention_offer=offer,
        steps=steps,
        mode="mock",
    )
