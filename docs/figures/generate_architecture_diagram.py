from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "00_system_architecture.png"


def box(ax, xy, w, h, text, facecolor, fontsize=9):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.2,
        edgecolor="#222222",
        facecolor=facecolor,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, wrap=True)


def arrow(ax, start, end):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=1.2,
            color="#333333",
        )
    )


def main() -> None:
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title(
        "Agentic Churn System Architecture\n(Prediction → Communication → Orchestrator → Dashboard)",
        fontsize=12,
        pad=12,
    )

    box(ax, (2.5, 6.6), 5.0, 0.9, "Streamlit Dashboard\n(risk · explanation · retention offer)", "#D6EAF8", 10)
    box(ax, (2.5, 4.8), 5.0, 1.0, "Orchestrator Agent (Google ADK)\nsequence · errors · assemble response", "#F9E79F", 10)
    box(ax, (0.5, 2.6), 4.0, 1.2, "Prediction Agent\nML model + SHAP tools\nP(churn) + top drivers", "#D5F5E3", 10)
    box(ax, (5.5, 2.6), 4.0, 1.2, "Communication Agent\nLLM (grounded prompt)\nrationale + retention offer", "#F5B7B1", 10)
    box(ax, (2.0, 0.6), 6.0, 1.1, "ML Training Layer (CRISP-DM)\nTelco data → preprocess → 5 models → best model + SHAP → joblib", "#E8DAEF", 10)

    arrow(ax, (5.0, 6.6), (5.0, 5.8))
    arrow(ax, (4.0, 4.8), (2.5, 3.8))
    arrow(ax, (6.0, 4.8), (7.5, 3.8))
    arrow(ax, (5.0, 2.6), (5.0, 1.7))

    ax.text(
        5.0,
        0.25,
        "Week 1-2 status: architecture + dashboard shell + mock agents; live ADK/ML integration next",
        ha="center",
        fontsize=8,
        style="italic",
        color="#444444",
    )

    fig.savefig(OUT, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
