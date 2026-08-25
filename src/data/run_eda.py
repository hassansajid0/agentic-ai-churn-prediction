from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.load_data import basic_profile, load_raw_dataset, project_paths

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["font.size"] = 10


def ensure_dirs(paths: dict[str, Path]) -> None:
    paths["figures"].mkdir(parents=True, exist_ok=True)
    paths["processed"].mkdir(parents=True, exist_ok=True)
    paths["reports"].mkdir(parents=True, exist_ok=True)


def plot_churn_distribution(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["Churn"].value_counts()
    colors = ["#2E86AB", "#E94F37"]
    bars = ax.bar(counts.index.astype(str), counts.values, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_title("Class Distribution: Churn vs Non-Churn")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Number of customers")
    total = counts.sum()
    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 40,
            f"{val:,}\n({val / total * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.savefig(out / "01_churn_distribution.png")
    plt.close(fig)


def plot_tenure_by_churn(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=df, x="tenure", hue="Churn", bins=24, multiple="stack", palette=["#2E86AB", "#E94F37"], ax=ax)
    ax.set_title("Tenure Distribution by Churn Status")
    ax.set_xlabel("Tenure (months)")
    fig.savefig(out / "02_tenure_by_churn.png")
    plt.close(fig)


def plot_contract_churn(df: pd.DataFrame, out: Path) -> None:
    ct = pd.crosstab(df["Contract"], df["Churn"], normalize="index") * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    ct.plot(kind="bar", stacked=False, ax=ax, color=["#2E86AB", "#E94F37"], edgecolor="black", linewidth=0.4)
    ax.set_title("Churn Rate by Contract Type (%)")
    ax.set_ylabel("Percentage within contract type")
    ax.set_xlabel("Contract")
    ax.legend(title="Churn")
    ax.tick_params(axis="x", rotation=15)
    fig.savefig(out / "03_contract_churn_rate.png")
    plt.close(fig)


def plot_monthly_charges(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(
        data=df,
        x="Churn",
        y="MonthlyCharges",
        hue="Churn",
        palette=["#2E86AB", "#E94F37"],
        legend=False,
        ax=ax,
    )
    ax.set_title("Monthly Charges by Churn Status")
    ax.set_ylabel("Monthly charges ($)")
    fig.savefig(out / "04_monthly_charges_boxplot.png")
    plt.close(fig)


def plot_internet_service(df: pd.DataFrame, out: Path) -> None:
    rate = df.groupby("InternetService")["ChurnBinary"].mean().sort_values(ascending=False) * 100
    fig, ax = plt.subplots(figsize=(6, 4))
    rate.plot(kind="bar", ax=ax, color="#F18F01", edgecolor="black", linewidth=0.4)
    ax.set_title("Churn Rate by Internet Service (%)")
    ax.set_ylabel("Churn rate (%)")
    ax.set_xlabel("Internet service")
    ax.tick_params(axis="x", rotation=15)
    for i, v in enumerate(rate.values):
        ax.text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=9)
    fig.savefig(out / "05_internet_service_churn.png")
    plt.close(fig)


def plot_payment_method(df: pd.DataFrame, out: Path) -> None:
    rate = df.groupby("PaymentMethod")["ChurnBinary"].mean().sort_values(ascending=False) * 100
    fig, ax = plt.subplots(figsize=(8, 4))
    rate.plot(kind="barh", ax=ax, color="#3A7D44", edgecolor="black", linewidth=0.4)
    ax.set_title("Churn Rate by Payment Method (%)")
    ax.set_xlabel("Churn rate (%)")
    fig.savefig(out / "06_payment_method_churn.png")
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, out: Path) -> None:
    numeric = df[["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "ChurnBinary"]].copy()
    corr = numeric.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, square=True)
    ax.set_title("Correlation Heatmap (Numeric Features + Churn)")
    fig.savefig(out / "07_correlation_heatmap.png")
    plt.close(fig)


def plot_tech_support(df: pd.DataFrame, out: Path) -> None:
    rate = df.groupby("TechSupport")["ChurnBinary"].mean().sort_values(ascending=False) * 100
    fig, ax = plt.subplots(figsize=(6, 4))
    rate.plot(kind="bar", ax=ax, color="#6A4C93", edgecolor="black", linewidth=0.4)
    ax.set_title("Churn Rate by Tech Support Subscription (%)")
    ax.set_ylabel("Churn rate (%)")
    ax.tick_params(axis="x", rotation=20)
    for i, v in enumerate(rate.values):
        ax.text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=9)
    fig.savefig(out / "08_tech_support_churn.png")
    plt.close(fig)


def categorical_churn_table(df: pd.DataFrame) -> pd.DataFrame:
    cats = [
        "Contract",
        "InternetService",
        "PaymentMethod",
        "TechSupport",
        "OnlineSecurity",
        "PaperlessBilling",
        "gender",
        "Partner",
        "Dependents",
    ]
    rows = []
    for col in cats:
        for level, grp in df.groupby(col):
            rows.append(
                {
                    "feature": col,
                    "level": str(level),
                    "n": int(len(grp)),
                    "churn_rate_pct": round(float(grp["ChurnBinary"].mean()) * 100, 2),
                }
            )
    return pd.DataFrame(rows).sort_values(["feature", "churn_rate_pct"], ascending=[True, False])


def write_markdown_report(profile: dict, cat_table: pd.DataFrame, paths: dict[str, Path]) -> None:
    missing_txt = (
        ", ".join(f"{k}: {v}" for k, v in profile["missing_values"].items())
        if profile["missing_values"]
        else "None"
    )
    top_risk = cat_table.sort_values("churn_rate_pct", ascending=False).head(8)

    lines = [
        "# Exploratory Data Analysis Summary",
        "",
        "**Dataset:** Telco Customer Churn  ",
        f"**Rows:** {profile['n_rows']:,}  ",
        f"**Columns (incl. derived):** {profile['n_columns']}  ",
        f"**Churn rate:** {profile['churn_rate_pct']}% "
        f"({profile['churn_count']:,} churners / {profile['non_churn_count']:,} non-churners)",
        "",
        "## Key findings",
        "",
        "1. **Class imbalance:** Approximately one in four customers churned "
        f"({profile['churn_rate_pct']}%). Resampling (e.g. SMOTE on the training set only) "
        "or class-weighted learning will be required, as stated in the project methodology.",
        "2. **Missing values:** Concentrated in `TotalCharges` "
        f"({missing_txt}). These correspond to customers with tenure = 0 (new sign-ups) "
        "and will be imputed or removed carefully before modelling.",
        "3. **Contract type** is a strong churn signal: month-to-month contracts show "
        "much higher churn than one-year or two-year contracts.",
        "4. **Tenure** is inversely associated with churn: short-tenure customers leave more often.",
        "5. **Monthly charges** tend to be higher among churners (see boxplot).",
        "6. **Fibre optic** internet and **electronic check** payment methods show elevated churn rates.",
        "7. Absence of **Tech Support** / **Online Security** is associated with higher churn, "
        "useful grounding features for the Communication Agent's retention offers.",
        "",
        "## Highest-churn categorical levels (sample)",
        "",
        "| Feature | Level | N | Churn rate % |",
        "|---------|-------|---|--------------|",
    ]
    for _, r in top_risk.iterrows():
        lines.append(f"| {r['feature']} | {r['level']} | {r['n']} | {r['churn_rate_pct']} |")

    lines += [
        "",
        "## Figures generated",
        "",
        "| File | Description |",
        "|------|-------------|",
        "| `01_churn_distribution.png` | Overall class balance |",
        "| `02_tenure_by_churn.png` | Tenure histogram by churn |",
        "| `03_contract_churn_rate.png` | Churn % by contract type |",
        "| `04_monthly_charges_boxplot.png` | Monthly charges by churn |",
        "| `05_internet_service_churn.png` | Churn % by internet service |",
        "| `06_payment_method_churn.png` | Churn % by payment method |",
        "| `07_correlation_heatmap.png` | Numeric feature correlations |",
        "| `08_tech_support_churn.png` | Churn % by tech support |",
        "",
        "## Implications for modelling and agents",
        "",
        "- Use **stratified** train/validation/test splits (70/15/15 as per specification).",
        "- Apply **SMOTE only on the training partition** to avoid leakage.",
        "- Prioritise **F1, recall, ROC-AUC, MCC** over raw accuracy (cost of missed churners).",
        "- SHAP explanations should surface contract, tenure, charges, support add-ons as candidates.",
        "- Communication Agent prompts can condition offers on segment (contract + tenure band + support).",
        "",
        "## Next steps",
        "",
        "1. Build `ColumnTransformer` preprocessing pipeline.",
        "2. Train baseline classifiers (LR, RF, XGBoost, SVM, CatBoost).",
        "3. Integrate SHAP and wrap models in the Prediction Agent.",
        "",
    ]
    (paths["reports"] / "EDA_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    paths = project_paths()
    ensure_dirs(paths)

    print("Loading dataset...")
    df = load_raw_dataset()
    profile = basic_profile(df)
    print(
        f"Loaded {profile['n_rows']:,} rows | churn rate {profile['churn_rate_pct']}% | "
        f"missing: {profile['missing_values'] or 'none'}"
    )

    print("Generating figures...")
    fig_dir = paths["figures"]
    plot_churn_distribution(df, fig_dir)
    plot_tenure_by_churn(df, fig_dir)
    plot_contract_churn(df, fig_dir)
    plot_monthly_charges(df, fig_dir)
    plot_internet_service(df, fig_dir)
    plot_payment_method(df, fig_dir)
    plot_correlation_heatmap(df, fig_dir)
    plot_tech_support(df, fig_dir)

    cat_table = categorical_churn_table(df)
    cat_table.to_csv(paths["processed"] / "categorical_churn_rates.csv", index=False)

    df.to_csv(paths["processed"] / "telco_cleaned_snapshot.csv", index=False)

    serialisable = {
        **profile,
        "missing_values": {str(k): int(v) for k, v in profile["missing_values"].items()},
    }
    (paths["processed"] / "eda_summary.json").write_text(
        json.dumps(serialisable, indent=2), encoding="utf-8"
    )

    write_markdown_report(profile, cat_table, paths)
    print(f"EDA complete. Figures → {fig_dir}")
    print(f"Report → {paths['reports'] / 'EDA_SUMMARY.md'}")


if __name__ == "__main__":
    main()
