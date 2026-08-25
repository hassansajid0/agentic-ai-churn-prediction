from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def project_paths() -> dict[str, Path]:
    return {
        "root": ROOT,
        "raw": ROOT / "data" / "raw" / "Telco-Customer-Churn.csv",
        "processed": ROOT / "data" / "processed",
        "figures": ROOT / "docs" / "figures",
        "reports": ROOT / "reports",
    }


def load_raw_dataset(path: Path | None = None) -> pd.DataFrame:
    paths = project_paths()
    csv_path = path or paths["raw"]
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. "
            "Place Telco-Customer-Churn.csv under data/raw/."
        )

    df = pd.read_csv(csv_path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["ChurnBinary"] = (df["Churn"].astype(str).str.strip().str.lower() == "yes").astype(int)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    return df


def basic_profile(df: pd.DataFrame) -> dict:
    n = len(df)
    churn_rate = float(df["ChurnBinary"].mean())
    missing = df.isna().sum()
    missing = missing[missing > 0].to_dict()
    return {
        "n_rows": n,
        "n_columns": int(df.shape[1]),
        "churn_count": int(df["ChurnBinary"].sum()),
        "non_churn_count": int((df["ChurnBinary"] == 0).sum()),
        "churn_rate": churn_rate,
        "churn_rate_pct": round(churn_rate * 100, 2),
        "missing_values": missing,
        "feature_columns": [c for c in df.columns if c not in ("customerID", "Churn", "ChurnBinary")],
        "dtypes": {k: str(v) for k, v in df.dtypes.items()},
    }


def get_customer_by_id(df: pd.DataFrame, customer_id: str) -> pd.Series | None:
    match = df.loc[df["customerID"] == customer_id]
    if match.empty:
        return None
    return match.iloc[0]


def sample_customers(df: pd.DataFrame, n: int = 20, random_state: int = 42) -> pd.DataFrame:
    n_churn = min(n // 2, int(df["ChurnBinary"].sum()))
    n_stay = n - n_churn
    churners = df[df["ChurnBinary"] == 1].sample(n=n_churn, random_state=random_state)
    stayers = df[df["ChurnBinary"] == 0].sample(n=n_stay, random_state=random_state)
    return pd.concat([churners, stayers], axis=0).sample(frac=1, random_state=random_state).reset_index(drop=True)
