from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def rounded(ax, x, y, w, h, text, face, edge="#1e293b", fs=9, tw=None):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=1.4,
        edgecolor=edge,
        facecolor=face,
        zorder=2,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        color="#0f172a",
        wrap=True,
        zorder=3,
        linespacing=1.25,
    )


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.5,
            color="#334155",
            zorder=1,
        )
    )


def save(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.25)
    plt.close(fig)
    print("wrote", path)


def fig_system_architecture():
    fig, ax = plt.subplots(figsize=(12, 7.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.set_title(
        "Figure 3.1  End to end agentic churn system architecture",
        fontsize=13,
        pad=14,
        color="#0f172a",
        weight="bold",
    )

    rounded(ax, 0.4, 5.7, 11.2, 0.9, "Streamlit dashboard\nCustomer lookup  |  Risk score  |  Explanation  |  Retention offer  |  Agent log", "#dbeafe", fs=10)
    rounded(ax, 3.2, 4.2, 5.6, 0.95, "Orchestrator Agent (Google ADK aligned)\nSequences agents  |  Handles errors  |  Assembles final JSON for UI", "#fef3c7", fs=10)

    rounded(ax, 0.5, 2.3, 5.0, 1.35, "Prediction Agent\nLoads trained ML pipeline\nComputes P(churn) and risk band\nRuns SHAP local attributions", "#dcfce7", fs=10)
    rounded(ax, 6.5, 2.3, 5.0, 1.35, "Communication Agent\nGemini LLM (grounded prompt)\nPlain English rationale\nPersonalised retention offer", "#ffe4e6", fs=10)

    rounded(ax, 0.5, 0.45, 11.0, 1.25, "ML training and model layer (CRISP DM)\nTelco data  →  clean/encode/scale  →  SMOTE on train only  →  LR / RF / XGBoost / SVM / CatBoost  →  best model + SHAP explainer (joblib)", "#ede9fe", fs=10)

    arrow(ax, 6.0, 5.7, 6.0, 5.2)
    arrow(ax, 4.8, 4.2, 3.0, 3.7)
    arrow(ax, 7.2, 4.2, 9.0, 3.7)
    arrow(ax, 3.0, 2.3, 6.0, 1.75)
    arrow(ax, 9.0, 2.3, 6.0, 1.75)

    ax.text(6.0, 0.15, "Data flow: raw customer features → trained model → SHAP drivers → generative explanation and offer → dashboard", ha="center", fontsize=8.5, color="#475569", style="italic")
    save(fig, "fig_3_1_system_architecture.png")


def fig_agent_workflow():
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.8)
    ax.axis("off")
    ax.set_title(
        "Figure 3.2  Runtime workflow for one customer lookup",
        fontsize=13,
        pad=12,
        color="#0f172a",
        weight="bold",
    )

    steps = [
        (0.3, "1. User selects\ncustomer in\nStreamlit"),
        (2.6, "2. Orchestrator\nstarts pipeline"),
        (4.9, "3. Prediction\nAgent: model\n+ SHAP"),
        (7.2, "4. Communication\nAgent: Gemini\ngrounded text"),
        (9.5, "5. Dashboard\nshows score,\nrationale, offer"),
    ]
    colors = ["#bfdbfe", "#fde68a", "#bbf7d0", "#fecdd3", "#ddd6fe"]
    for (x, text), c in zip(steps, colors):
        rounded(ax, x, 1.5, 2.1, 1.8, text, c, fs=9)
    for i in range(4):
        x1 = steps[i][0] + 2.1
        x2 = steps[i + 1][0]
        arrow(ax, x1 + 0.02, 2.4, x2 - 0.02, 2.4)

    ax.text(6.0, 0.55, "Latency target: under 3 seconds per lookup (excluding occasional slow network calls to the LLM API)", ha="center", fontsize=8.5, color="#475569")
    save(fig, "fig_3_2_runtime_workflow.png")


def fig_ml_pipeline():
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    ax.set_title(
        "Figure 3.3  Machine learning pipeline and model selection",
        fontsize=13,
        pad=12,
        color="#0f172a",
        weight="bold",
    )

    boxes = [
        (0.35, 3.2, 2.1, 1.3, "Raw Telco\ndata\n7,043 rows", "#e0f2fe"),
        (2.8, 3.2, 2.1, 1.3, "Clean +\nencode +\nscale", "#fef9c3"),
        (5.25, 3.2, 2.1, 1.3, "Stratified\n70 / 15 / 15\nsplit", "#dcfce7"),
        (7.7, 3.2, 2.0, 1.3, "SMOTE /nSMOTEENN\non train only", "#ffe4e6"),
        (10.0, 3.2, 1.7, 1.3, "Train five\nclassifiers", "#ede9fe"),
    ]
    # fix typo in SMOTE box text
    boxes[3] = (7.7, 3.2, 2.0, 1.3, "SMOTE\nSMOTEENN\ntrain only", "#ffe4e6")
    for x, y, w, h, t, c in boxes:
        rounded(ax, x, y, w, h, t, c, fs=9)
    for i in range(4):
        x1 = boxes[i][0] + boxes[i][2]
        x2 = boxes[i + 1][0]
        arrow(ax, x1, 3.85, x2, 3.85)

    models = ["Logistic\nRegression", "Random\nForest", "XGBoost", "SVM\n(RBF)", "CatBoost"]
    for i, m in enumerate(models):
        rounded(ax, 0.5 + i * 2.3, 1.1, 2.05, 1.2, m, "#f1f5f9", fs=9)
    rounded(ax, 3.5, 0.15, 5.0, 0.7, "Select best model by validation F1  |  report test F1, recall, ROC AUC, MCC  |  SHAP", "#cffafe", fs=9)
    for i in range(5):
        arrow(ax, 1.5 + i * 2.3, 1.1, 6.0, 0.85)
    save(fig, "fig_3_3_ml_pipeline.png")


def fig_crisp_dm():
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.5)
    ax.axis("off")
    ax.set_title(
        "Figure 3.4  Research process mapped to CRISP DM with agentic extension",
        fontsize=12,
        pad=12,
        weight="bold",
    )
    stages = [
        "Business\nunderstanding",
        "Data\nunderstanding",
        "Data\npreparation",
        "Modelling",
        "Evaluation",
        "Deployment\n(demo)",
    ]
    for i, s in enumerate(stages):
        rounded(ax, 0.35 + i * 1.8, 2.0, 1.6, 1.4, s, "#e2e8f0", fs=8.5)
        if i < 5:
            arrow(ax, 0.35 + i * 1.8 + 1.6, 2.7, 0.35 + (i + 1) * 1.8, 2.7)
    rounded(ax, 2.5, 0.35, 6.0, 1.1, "Agentic extension: Prediction Agent + Communication Agent + Orchestrator + Streamlit dashboard", "#fef3c7", fs=9)
    save(fig, "fig_3_4_crisp_dm.png")


if __name__ == "__main__":
    fig_system_architecture()
    fig_agent_workflow()
    fig_ml_pipeline()
    fig_crisp_dm()
    print("all diagrams done")
