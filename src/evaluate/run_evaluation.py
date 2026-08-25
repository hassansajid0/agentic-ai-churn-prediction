from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.orchestrator import OrchestratorAgent
from src.data.load_data import load_raw_dataset, project_paths
from src.models.train import load_training_meta


def score_text_rubric(explanation: str, offer: str, drivers: list[dict]) -> dict[str, float]:
    scores = {}
    driver_names = " ".join(d.get("feature", "") for d in drivers).lower()
    expl_l = explanation.lower()
    offer_l = offer.lower()

    grounding_hits = sum(1 for token in ["contract", "tenure", "charge", "tech", "payment", "internet"] if token in expl_l)
    scores["factual_grounding"] = min(5.0, 2.5 + grounding_hits * 0.5)
    if any(part.lower().split("=")[0] in expl_l for part in driver_names.split() if "=" in part):
        scores["factual_grounding"] = min(5.0, scores["factual_grounding"] + 0.5)

    scores["clarity"] = 5.0 if 40 <= len(explanation) <= 600 else 3.5
    scores["relevance"] = 5.0 if any(k in offer_l for k in ["offer", "retention", "contract", "support", "email", "loyalty", "discount", "upgrade", "check"]) else 3.0
    scores["tone"] = 5.0 if not any(k in offer_l for k in ["stupid", "idiot", "hate"]) else 1.0
    scores["average"] = float(np.mean(list(scores.values())))
    return scores


def main() -> None:
    paths = project_paths()
    out_dir = paths["reports"]
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = load_training_meta()
    df = load_raw_dataset()
    orch = OrchestratorAgent()

    sample = pd.concat(
        [
            df[df["ChurnBinary"] == 1].sample(n=12, random_state=42),
            df[df["ChurnBinary"] == 0].sample(n=8, random_state=42),
        ]
    ).sample(frac=1, random_state=42)

    rows_out = []
    latencies = []
    rubric_scores = []

    for _, row in sample.iterrows():
        t0 = time.perf_counter()
        result = orch.run(row)
        latency = time.perf_counter() - t0
        latencies.append(latency)
        rubric = score_text_rubric(result.explanation, result.retention_offer, result.top_drivers)
        rubric_scores.append(rubric["average"])
        rows_out.append(
            {
                "customerID": result.customer_id,
                "churn_probability": result.churn_probability,
                "risk_band": result.risk_band,
                "model_name": result.model_name,
                "communication_mode": result.communication_mode,
                "latency_seconds": round(latency, 4),
                "rubric_average": round(rubric["average"], 3),
                "explanation": result.explanation,
                "retention_offer": result.retention_offer,
            }
        )

    summary = {
        "training_summary": {
            "best_model_name": meta.get("best_model_name"),
            "final_test_metrics": meta.get("final_test_metrics"),
            "f1_target": meta.get("f1_target"),
            "f1_target_met": meta.get("f1_target_met"),
            "comparison": meta.get("comparison"),
            "threshold": meta.get("threshold"),
        },
        "generative_evaluation": {
            "n_samples": len(rows_out),
            "mean_rubric": round(float(np.mean(rubric_scores)), 3),
            "target_rubric": 4.0,
            "rubric_target_met": bool(float(np.mean(rubric_scores)) >= 4.0),
        },
        "latency_evaluation": {
            "mean_seconds": round(float(np.mean(latencies)), 4),
            "p95_seconds": round(float(np.percentile(latencies, 95)), 4),
            "target_seconds": 3.0,
            "mean_under_target": bool(float(np.mean(latencies)) < 3.0),
        },
        "samples": rows_out,
    }

    out_json = out_dir / "EVALUATION_RESULTS.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# System Evaluation Results",
        "",
        f"Best model: **{meta.get('best_model_name')}**",
        f"Test metrics: `{json.dumps(meta.get('final_test_metrics'))}`",
        f"F1 target 0.80 met: **{meta.get('f1_target_met')}**",
        "",
        f"Generative rubric mean (n={len(rows_out)}): **{summary['generative_evaluation']['mean_rubric']} / 5**",
        f"Mean end to end latency: **{summary['latency_evaluation']['mean_seconds']} s** (target under 3 s)",
        "",
        "Sample outputs are stored in EVALUATION_RESULTS.json.",
        "",
    ]
    (out_dir / "EVALUATION_RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in summary if k != "samples"}, indent=2))
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
