from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from src.agents.prediction_agent import AgentStep
from src.data.load_data import project_paths
from src.models.predict_service import PredictionOutput

ROOT = project_paths()["root"]
load_dotenv(ROOT / ".env")


@dataclass
class CommunicationOutput:
    explanation: str
    retention_offer: str
    mode: str


class CommunicationAgent:
    name = "Communication Agent"

    def __init__(self) -> None:
        self.api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        self.model_name = os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest")
        self._client = None

    def _ensure_client(self):
        if self._client is not None:
            return self._client
        if not self.api_key:
            return None
        try:
            import google.generativeai as genai

            genai.configure(api_key=self.api_key)
            self._client = genai.GenerativeModel(self.model_name)
            return self._client
        except Exception:
            return None

    def run(self, row: pd.Series, prediction: PredictionOutput) -> tuple[CommunicationOutput, AgentStep]:
        client = self._ensure_client()
        if client is None:
            out = self._fallback(row, prediction)
            step = AgentStep(
                agent=self.name,
                status="complete",
                summary="Generated grounded explanation and offer using fallback template (LLM unavailable).",
            )
            return out, step

        prompt = self._build_prompt(row, prediction)
        try:
            response = client.generate_content(prompt)
            text = (response.text or "").strip()
            parsed = self._parse_response(text)
            if not parsed["explanation"] or not parsed["retention_offer"]:
                raise ValueError("Incomplete LLM response")
            out = CommunicationOutput(
                explanation=parsed["explanation"],
                retention_offer=parsed["retention_offer"],
                mode="live_gemini",
            )
            step = AgentStep(
                agent=self.name,
                status="complete",
                summary="Generated plain English rationale and personalised retention offer via Gemini, grounded in SHAP drivers.",
            )
            return out, step
        except Exception as exc:
            out = self._fallback(row, prediction)
            step = AgentStep(
                agent=self.name,
                status="complete",
                summary=f"LLM call failed ({type(exc).__name__}); used grounded fallback template.",
            )
            return out, step

    def _build_prompt(self, row: pd.Series, prediction: PredictionOutput) -> str:
        profile = {
            "customerID": str(row.get("customerID", "")),
            "Contract": str(row.get("Contract", "")),
            "tenure": int(row.get("tenure", 0) or 0),
            "MonthlyCharges": float(row.get("MonthlyCharges", 0) or 0),
            "InternetService": str(row.get("InternetService", "")),
            "TechSupport": str(row.get("TechSupport", "")),
            "OnlineSecurity": str(row.get("OnlineSecurity", "")),
            "PaymentMethod": str(row.get("PaymentMethod", "")),
            "PaperlessBilling": str(row.get("PaperlessBilling", "")),
        }
        drivers = prediction.top_drivers
        return (
            "You are a telecom retention specialist assistant.\n"
            "Use ONLY the customer attributes and SHAP drivers provided.\n"
            "Do not invent facts that are not in the inputs.\n"
            "Write for a non technical business user.\n\n"
            f"Churn probability: {prediction.churn_probability:.1%}\n"
            f"Risk band: {prediction.risk_band}\n"
            f"Customer profile JSON: {json.dumps(profile)}\n"
            f"Top SHAP drivers JSON: {json.dumps(drivers)}\n\n"
            "Return exactly this format:\n"
            "EXPLANATION: <2 to 4 sentences>\n"
            "OFFER: <1 to 3 sentences with a concrete retention action>\n"
        )

    def _parse_response(self, text: str) -> dict[str, str]:
        expl = ""
        offer = ""
        m1 = re.search(r"EXPLANATION:\s*(.+?)(?:\n\s*OFFER:|\Z)", text, flags=re.I | re.S)
        m2 = re.search(r"OFFER:\s*(.+)\Z", text, flags=re.I | re.S)
        if m1:
            expl = m1.group(1).strip()
        if m2:
            offer = m2.group(1).strip()
        if not expl and not offer:
            parts = text.split("\n", 1)
            expl = parts[0].strip()
            offer = parts[1].strip() if len(parts) > 1 else "Contact the customer with a personalised loyalty review."
        return {"explanation": expl, "retention_offer": offer}

    def _fallback(self, row: pd.Series, prediction: PredictionOutput) -> CommunicationOutput:
        drivers = prediction.top_drivers[:3]
        driver_txt = ", ".join(d["feature"] for d in drivers) if drivers else "key account factors"
        expl = (
            f"This customer is at {prediction.risk_band.lower()} risk of leaving "
            f"(estimated churn probability {prediction.churn_probability:.0%}). "
            f"The main contributing factors are {driver_txt}. "
            f"Contract type is {row.get('Contract')}, tenure is {int(row.get('tenure', 0) or 0)} months, "
            f"and monthly charges are ${float(row.get('MonthlyCharges', 0) or 0):.2f}."
        )
        contract = str(row.get("Contract", ""))
        has_tech = str(row.get("TechSupport", "")) == "Yes"
        if prediction.churn_probability >= 0.70:
            offer = (
                "Offer 20% off a 12 month contract upgrade for the next billing cycle, "
                "framed as a loyalty reward."
            )
            if not has_tech:
                offer += " Include 3 months of Tech Support free as a value add."
        elif prediction.churn_probability >= 0.40:
            offer = (
                "Send a targeted retention email with a modest service upgrade "
                "(for example streaming or security add on at 50% for 3 months)."
            )
            if int(row.get("tenure", 0) or 0) <= 12:
                offer += " Emphasise onboarding support for newer customers."
        else:
            offer = (
                "No aggressive discount is required. Send a proactive satisfaction check in "
                "and highlight loyalty benefits."
            )
        if contract == "Month-to-month" and prediction.churn_probability >= 0.40:
            offer += " Prioritise conversion from month to month to a longer commitment."
        return CommunicationOutput(explanation=expl, retention_offer=offer, mode="grounded_fallback")
