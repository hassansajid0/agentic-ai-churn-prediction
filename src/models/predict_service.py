from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from src.data.preprocess import load_preprocess_bundle, row_to_feature_frame, transform_xy
from src.models.explain import ShapExplainer
from src.models.train import load_best_model, load_training_meta


@dataclass
class PredictionOutput:
    customer_id: str
    churn_probability: float
    risk_band: str
    top_drivers: list[dict[str, Any]]
    model_name: str
    threshold: float
    mode: str = "live"


def risk_band(p: float) -> str:
    if p >= 0.70:
        return "High"
    if p >= 0.40:
        return "Medium"
    return "Low"


@lru_cache(maxsize=1)
def get_runtime() -> dict[str, Any]:
    meta = load_training_meta()
    model = load_best_model()
    bundle = load_preprocess_bundle()
    explainer = ShapExplainer(
        model=model,
        background=np.asarray(bundle["X_train"], dtype=float),
        feature_names=list(meta["feature_names"]),
    )
    return {
        "meta": meta,
        "model": model,
        "bundle": bundle,
        "explainer": explainer,
    }


def predict_row(row: pd.Series) -> PredictionOutput:
    rt = get_runtime()
    meta = rt["meta"]
    model = rt["model"]
    bundle = rt["bundle"]
    explainer = rt["explainer"]

    frame = row_to_feature_frame(row, meta["feature_columns"])
    Xt, _ = transform_xy(
        bundle["preprocessor"],
        frame,
        cat_cols=list(bundle.get("cat_cols", [])),
    )
    if hasattr(model, "predict_proba"):
        prob = float(model.predict_proba(Xt)[0, 1])
    else:
        pred = float(model.predict(Xt)[0])
        prob = pred
    drivers = explainer.local_drivers(Xt[0], top_k=5)
    cid = str(row.get("customerID", "unknown"))
    return PredictionOutput(
        customer_id=cid,
        churn_probability=round(prob, 4),
        risk_band=risk_band(prob),
        top_drivers=drivers,
        model_name=str(meta.get("best_model_name", "unknown")),
        threshold=float(meta.get("threshold", 0.5)),
        mode="live",
    )


def artefacts_ready() -> bool:
    try:
        get_runtime()
        return True
    except Exception:
        return False
