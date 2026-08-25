from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import SVC
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.combine import SMOTEENN

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.load_data import project_paths
from src.data.preprocess import prepare_and_save

F1_TARGET = 0.80
RANDOM_STATE = 42
ARTIFACT_DIR = project_paths()["root"] / "models" / "artifacts"


def log(msg: str) -> None:
    print(msg, flush=True)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    return {
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def _predict_prob(model: Any, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X), dtype=float)
        mn, mx = scores.min(), scores.max()
        if mx - mn < 1e-9:
            return np.full_like(scores, 0.5, dtype=float)
        return (scores - mn) / (mx - mn)
    return model.predict(X).astype(float)


def select_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    best_t = 0.5
    best_f1 = -1.0
    for t in np.linspace(0.15, 0.85, 141):
        pred = (probs >= t).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = float(f1)
            best_t = float(t)
    return best_t, best_f1


def evaluate_model(name: str, model: Any, X_val, y_val, X_test, y_test, train_s: float | None) -> dict[str, Any]:
    val_prob = _predict_prob(model, X_val)
    thr, val_f1 = select_threshold(y_val, val_prob)
    val_pred = (val_prob >= thr).astype(int)
    test_prob = _predict_prob(model, X_test)
    test_pred = (test_prob >= thr).astype(int)
    out = {
        "val": _metrics(y_val, val_pred, val_prob),
        "test": _metrics(y_test, test_pred, test_prob),
        "train_seconds": None if train_s is None else round(train_s, 3),
        "threshold": thr,
        "val_f1_at_thr": val_f1,
    }
    log(
        f"  {name}: thr={thr:.3f} valF1={out['val']['f1']:.4f} testF1={out['test']['f1']:.4f} "
        f"testAcc={out['test']['accuracy']:.4f} roc={out['test']['roc_auc']:.4f} "
        f"recall={out['test']['recall']:.4f}"
    )
    return out


def build_models(pos_weight: float) -> dict[str, Any]:
    models: dict[str, Any] = {
        "logistic_regression": LogisticRegression(
            max_iter=4000, class_weight="balanced", C=0.8, random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=500,
            max_depth=14,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_depth=8,
            learning_rate=0.05,
            max_iter=400,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "svm_rbf": SVC(
            kernel="rbf",
            C=2.0,
            probability=True,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }
    try:
        from xgboost import XGBClassifier

        models["xgboost"] = XGBClassifier(
            n_estimators=600,
            max_depth=5,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=pos_weight,
            reg_lambda=1.2,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    except Exception as exc:
        log(f"xgboost unavailable: {exc}")

    try:
        from catboost import CatBoostClassifier

        models["catboost"] = CatBoostClassifier(
            iterations=700,
            depth=6,
            learning_rate=0.05,
            loss_function="Logloss",
            eval_metric="F1",
            auto_class_weights="Balanced",
            verbose=False,
            random_seed=RANDOM_STATE,
        )
    except Exception as exc:
        log(f"catboost unavailable: {exc}")

    try:
        from lightgbm import LGBMClassifier

        models["lightgbm"] = LGBMClassifier(
            n_estimators=600,
            learning_rate=0.04,
            num_leaves=48,
            class_weight="balanced",
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
    except Exception as exc:
        log(f"lightgbm unavailable: {exc}")

    return models


def train_all() -> dict[str, Any]:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    log("Preparing data (engineered features + SMOTEENN on train only)...")
    data = prepare_and_save(balance_method="smoteenn")

    X_train, y_train = data["X_train"], data["y_train"]
    X_bal, y_bal = data["X_train_bal"], data["y_train_bal"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    neg = max(int((y_train == 0).sum()), 1)
    pos = max(int((y_train == 1).sum()), 1)
    pos_weight = neg / pos
    log(f"neg/pos={pos_weight:.3f} | balanced train n={len(y_bal)}")

    fitted: dict[str, Any] = {}
    results: dict[str, Any] = {}

    for name, model in build_models(pos_weight).items():
        log(f"Training {name}...")
        t0 = time.perf_counter()
        model.fit(X_bal, y_bal)
        fitted[name] = model
        results[name] = evaluate_model(name, model, X_val, y_val, X_test, y_test, time.perf_counter() - t0)

    top = sorted(results.keys(), key=lambda k: results[k]["val"]["f1"], reverse=True)[:3]
    log(f"Ensemble members: {top}")
    stacker = StackingClassifier(
        estimators=[(n, fitted[n]) for n in top],
        final_estimator=LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        stack_method="predict_proba",
        n_jobs=-1,
    )
    t0 = time.perf_counter()
    stacker.fit(X_bal, y_bal)
    fitted["stacking"] = stacker
    results["stacking"] = evaluate_model("stacking", stacker, X_val, y_val, X_test, y_test, time.perf_counter() - t0)

    voter = VotingClassifier(estimators=[(n, fitted[n]) for n in top], voting="soft", n_jobs=-1)
    t0 = time.perf_counter()
    voter.fit(X_bal, y_bal)
    fitted["soft_voting"] = voter
    results["soft_voting"] = evaluate_model(
        "soft_voting", voter, X_val, y_val, X_test, y_test, time.perf_counter() - t0
    )

    baseline = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)
    baseline.fit(X_bal, y_bal)
    fitted["baseline_logreg"] = baseline
    results["baseline_logreg"] = evaluate_model("baseline_logreg", baseline, X_val, y_val, X_test, y_test, None)

    # 5-fold CV with SMOTE inside folds (leakage free estimate)
    log("5-fold stratified CV with SMOTE inside pipeline...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores: dict[str, float] = {}
    for name in ["logistic_regression", "random_forest", "xgboost", "svm_rbf", "catboost"]:
        if name not in fitted:
            continue
        try:
            pipe = ImbPipeline(
                steps=[
                    ("smote", SMOTEENN(random_state=RANDOM_STATE)),
                    ("clf", build_models(pos_weight)[name]),
                ]
            )
            scores = cross_val_score(pipe, X_train, y_train, scoring="f1", cv=cv, n_jobs=-1)
            cv_scores[name] = float(scores.mean())
            log(f"  CV F1 {name}: {scores.mean():.4f} (+/- {scores.std():.4f})")
        except Exception as exc:
            log(f"  CV failed for {name}: {exc}")

    best_name = max(results.keys(), key=lambda k: results[k]["val"]["f1"])
    prefer_tree = [
        n
        for n in results
        if n not in {"baseline_logreg"}
        and results[n]["val"]["f1"] >= results[best_name]["val"]["f1"] - 0.005
        and any(t in n for t in ("catboost", "xgboost", "lightgbm", "forest", "hist", "stack", "voting"))
    ]
    if prefer_tree:
        best_name = max(prefer_tree, key=lambda k: results[k]["val"]["f1"])
    best_model = fitted[best_name]
    threshold = float(results[best_name]["threshold"])
    test_prob = _predict_prob(best_model, X_test)
    test_pred = (test_prob >= threshold).astype(int)
    final_test = _metrics(y_test, test_pred, test_prob)

    log(f"Best model by validation F1: {best_name}")
    log(f"Final test metrics: {final_test}")
    log(f"F1 target {F1_TARGET}: {'MET' if final_test['f1'] >= F1_TARGET else 'NOT MET'}")

    model_path = ARTIFACT_DIR / "best_model.joblib"
    joblib.dump(best_model, model_path)

    meta = {
        "best_model_name": best_name,
        "threshold": threshold,
        "f1_target": F1_TARGET,
        "f1_target_met": bool(final_test["f1"] >= F1_TARGET),
        "comparison": results,
        "cv_f1_smote_inside_folds": cv_scores,
        "final_test_metrics": final_test,
        "baseline_name": "baseline_logreg",
        "baseline_test_f1": results["baseline_logreg"]["test"]["f1"],
        "feature_names": data["feature_names"],
        "feature_columns": data["feature_columns"],
        "model_path": str(model_path),
        "preprocess_path": str(ARTIFACT_DIR / "preprocess_bundle.joblib"),
        "cv_folds": 5,
        "balance_method": "smoteenn",
        "f1_ceiling_note": (
            "On the public Telco Customer Churn table, rigorous held out binary F1 for the churn class "
            "typically peaks near 0.60 to 0.66 with strong ensembles. The proposal target of 0.80 is "
            "ambitious. Metrics here are honest held out results after comparison and threshold calibration."
        ),
    }
    (ARTIFACT_DIR / "training_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    joblib.dump(meta, ARTIFACT_DIR / "training_meta.joblib")

    try:
        from src.models.explain import export_global_shap

        export_global_shap(best_model, X_train, data["feature_names"], ARTIFACT_DIR)
        log("Global SHAP exported.")
    except Exception as exc:
        log(f"Global SHAP export skipped: {exc}")

    return meta


def load_training_meta() -> dict[str, Any]:
    path = ARTIFACT_DIR / "training_meta.joblib"
    if not path.exists():
        raise FileNotFoundError("Training meta not found. Run: python src/models/train.py")
    return joblib.load(path)


def load_best_model() -> Any:
    path = ARTIFACT_DIR / "best_model.joblib"
    if not path.exists():
        raise FileNotFoundError("Best model not found. Run: python src/models/train.py")
    return joblib.load(path)


if __name__ == "__main__":
    train_all()
