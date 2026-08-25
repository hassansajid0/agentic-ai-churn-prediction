from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.data.load_data import load_raw_dataset, project_paths

TARGET = "ChurnBinary"
ID_COL = "customerID"
DROP_COLS = [ID_COL, "Churn", TARGET]

RANDOM_STATE = 42
TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15

SERVICE_COLS = [
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    tenure = out["tenure"].replace(0, 1).astype(float)
    out["avg_monthly_from_total"] = out["TotalCharges"] / tenure
    out["charge_diff"] = out["MonthlyCharges"] - out["avg_monthly_from_total"]
    out["tenure_bin"] = pd.cut(
        out["tenure"],
        bins=[-0.1, 6, 12, 24, 48, 1000],
        labels=["0_6", "7_12", "13_24", "25_48", "49_plus"],
    ).astype(str)
    out["monthly_bin"] = pd.cut(
        out["MonthlyCharges"],
        bins=[-0.1, 35, 55, 70, 90, 200],
        labels=["low", "mid_low", "mid", "mid_high", "high"],
    ).astype(str)

    def is_yes(series: pd.Series) -> pd.Series:
        return series.astype(str).isin(["Yes", "Fiber optic", "DSL"]).astype(int)

    service_yes = []
    for c in SERVICE_COLS:
        if c in out.columns:
            flag = is_yes(out[c])
            out[f"{c}_active"] = flag
            service_yes.append(flag)
    if service_yes:
        out["n_services"] = np.sum(np.column_stack(service_yes), axis=1)
    else:
        out["n_services"] = 0

    out["is_month_to_month"] = (out["Contract"].astype(str) == "Month-to-month").astype(int)
    out["is_two_year"] = (out["Contract"].astype(str) == "Two year").astype(int)
    out["no_tech_support"] = (out["TechSupport"].astype(str) == "No").astype(int)
    out["no_online_security"] = (out["OnlineSecurity"].astype(str) == "No").astype(int)
    out["fiber"] = (out["InternetService"].astype(str) == "Fiber optic").astype(int)
    out["electronic_check"] = (out["PaymentMethod"].astype(str) == "Electronic check").astype(int)
    out["paperless"] = (out["PaperlessBilling"].astype(str) == "Yes").astype(int)
    out["has_partner"] = (out["Partner"].astype(str) == "Yes").astype(int)
    out["has_dependents"] = (out["Dependents"].astype(str) == "Yes").astype(int)
    out["senior"] = out["SeniorCitizen"].astype(int)
    out["high_monthly"] = (out["MonthlyCharges"] >= 70).astype(int)
    out["low_tenure"] = (out["tenure"] <= 12).astype(int)
    out["risk_combo_mtm_low_tenure"] = out["is_month_to_month"] * out["low_tenure"]
    out["risk_combo_fiber_high_charge"] = out["fiber"] * out["high_monthly"]
    out["risk_combo_no_support_mtm"] = out["no_tech_support"] * out["is_month_to_month"]
    out["risk_combo_elec_mtm"] = out["electronic_check"] * out["is_month_to_month"]
    out["log_tenure"] = np.log1p(out["tenure"].astype(float))
    out["log_monthly"] = np.log1p(out["MonthlyCharges"].astype(float))
    out["log_total"] = np.log1p(out["TotalCharges"].astype(float).clip(lower=0))
    out["monthly_x_tenure"] = out["MonthlyCharges"] * out["tenure"]
    return out


def feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = add_engineered_features(df)
    cols = [c for c in df.columns if c not in DROP_COLS]
    return df[cols].copy()


KNOWN_CAT = {
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "tenure_bin",
    "monthly_bin",
}


def split_feature_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    cat_cols = []
    num_cols = []
    for c in X.columns:
        dt = str(X[c].dtype)
        if c in KNOWN_CAT or dt in {"object", "string", "str", "category"} or dt.startswith("string"):
            cat_cols.append(c)
        else:
            num_cols.append(c)
    return num_cols, cat_cols


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ],
        remainder="drop",
    )


def impute_total_charges(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "TotalCharges" in out.columns and out["TotalCharges"].isna().any():
        median_val = float(out.loc[out["TotalCharges"].notna(), "TotalCharges"].median())
        out["TotalCharges"] = out["TotalCharges"].fillna(median_val)
    return out


def make_splits(df: pd.DataFrame) -> dict[str, Any]:
    df = impute_total_charges(df)
    y = df[TARGET].astype(int)
    X = feature_frame(df)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=(VAL_SIZE + TEST_SIZE),
        random_state=RANDOM_STATE,
        stratify=y,
    )
    relative_test = TEST_SIZE / (VAL_SIZE + TEST_SIZE)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_test,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )
    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "feature_columns": list(X.columns),
    }


def _coerce_frame(X: pd.DataFrame, cat_cols: list[str] | None = None) -> pd.DataFrame:
    out = X.copy()
    for c in out.columns:
        if cat_cols is not None and c in cat_cols:
            out[c] = out[c].astype(str)
        elif str(out[c].dtype) in {"string", "str"} or str(out[c].dtype).startswith("string"):
            out[c] = out[c].astype(str)
        elif out[c].dtype == object:
            out[c] = out[c].astype(str)
    return out


def fit_preprocessor(X_train: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    num_cols, cat_cols = split_feature_types(X_train)
    pre = build_preprocessor(num_cols, cat_cols)
    Xc = _coerce_frame(X_train, cat_cols=cat_cols)
    pre.fit(Xc)
    return pre, num_cols, cat_cols


def transform_xy(
    pre: ColumnTransformer,
    X: pd.DataFrame,
    y: pd.Series | None = None,
    cat_cols: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    Xc = _coerce_frame(X, cat_cols=cat_cols)
    Xt = pre.transform(Xc)
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()
    Xt = np.asarray(Xt, dtype=float)
    yt = None if y is None else np.asarray(y, dtype=int)
    return Xt, yt


def smote_train(X_train: np.ndarray, y_train: np.ndarray, method: str = "smote") -> tuple[np.ndarray, np.ndarray]:
    if method == "smoteenn":
        sampler = SMOTEENN(random_state=RANDOM_STATE)
    else:
        sampler = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
    return sampler.fit_resample(X_train, y_train)


def get_feature_names(pre: ColumnTransformer, num_cols: list[str], cat_cols: list[str]) -> list[str]:
    names: list[str] = list(num_cols)
    if cat_cols:
        ohe = pre.named_transformers_["cat"]
        names.extend(list(ohe.get_feature_names_out(cat_cols)))
    return names


def save_preprocess_bundle(bundle: dict[str, Any], path: Path | None = None) -> Path:
    paths = project_paths()
    out = path or (paths["root"] / "models" / "artifacts" / "preprocess_bundle.joblib")
    out.parent.mkdir(parents=True, exist_ok=True)
    slim = {
        "preprocessor": bundle["preprocessor"],
        "num_cols": bundle["num_cols"],
        "cat_cols": bundle["cat_cols"],
        "feature_names": bundle["feature_names"],
        "feature_columns": bundle["feature_columns"],
        "X_train": bundle["X_train"],
        "y_train": bundle["y_train"],
        "X_train_bal": bundle["X_train_bal"],
        "y_train_bal": bundle["y_train_bal"],
        "X_val": bundle["X_val"],
        "y_val": bundle["y_val"],
        "X_test": bundle["X_test"],
        "y_test": bundle["y_test"],
        "random_state": bundle["random_state"],
    }
    joblib.dump(slim, out)
    return out


def load_preprocess_bundle(path: Path | None = None) -> dict[str, Any]:
    paths = project_paths()
    p = path or (paths["root"] / "models" / "artifacts" / "preprocess_bundle.joblib")
    if not p.exists():
        raise FileNotFoundError(f"Preprocess bundle not found: {p}")
    return joblib.load(p)


def prepare_and_save(balance_method: str = "smoteenn") -> dict[str, Any]:
    df = load_raw_dataset()
    splits = make_splits(df)
    pre, num_cols, cat_cols = fit_preprocessor(splits["X_train"])
    X_train, y_train = transform_xy(pre, splits["X_train"], splits["y_train"], cat_cols=cat_cols)
    X_val, y_val = transform_xy(pre, splits["X_val"], splits["y_val"], cat_cols=cat_cols)
    X_test, y_test = transform_xy(pre, splits["X_test"], splits["y_test"], cat_cols=cat_cols)
    X_train_bal, y_train_bal = smote_train(X_train, y_train, method=balance_method)
    feature_names = get_feature_names(pre, num_cols, cat_cols)

    bundle = {
        "preprocessor": pre,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "feature_names": feature_names,
        "feature_columns": splits["feature_columns"],
        "X_train": X_train,
        "y_train": y_train,
        "X_train_bal": X_train_bal,
        "y_train_bal": y_train_bal,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "random_state": RANDOM_STATE,
        "balance_method": balance_method,
    }
    save_preprocess_bundle(bundle)
    return bundle


def row_to_feature_frame(row: pd.Series, feature_columns: list[str]) -> pd.DataFrame:
    raw = row.to_dict()
    tmp = pd.DataFrame([raw])
    if "TotalCharges" in tmp.columns:
        tmp["TotalCharges"] = pd.to_numeric(tmp["TotalCharges"], errors="coerce")
    tmp = impute_total_charges(tmp)
    tmp = add_engineered_features(tmp)
    data = {c: [tmp.iloc[0][c] if c in tmp.columns else np.nan] for c in feature_columns}
    frame = pd.DataFrame(data)
    if "TotalCharges" in frame.columns:
        frame["TotalCharges"] = pd.to_numeric(frame["TotalCharges"], errors="coerce").fillna(0.0)
    for c in frame.columns:
        if str(frame[c].dtype) in {"string", "str"} or frame[c].dtype == object:
            frame[c] = frame[c].astype(str)
    return frame
