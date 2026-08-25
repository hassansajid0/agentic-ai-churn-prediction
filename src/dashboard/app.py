from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.orchestrator import run_pipeline
from src.data.load_data import basic_profile, load_raw_dataset
from src.models.predict_service import artefacts_ready

st.set_page_config(
    page_title="Telco Churn Agent Dashboard",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def get_data() -> pd.DataFrame:
    return load_raw_dataset()


def risk_color(band: str) -> str:
    return {"High": "#E94F37", "Medium": "#F18F01", "Low": "#2E86AB"}.get(band, "#333333")


def main() -> None:
    st.title("📡 Agentic AI: Customer Churn & Retention")
    ready = artefacts_ready()
    mode_label = "LIVE model + agents" if ready else "Model artefacts missing (train first)"
    st.caption(
        "Telco Churn Analytics  ·  "
        "Prediction Agent → Communication Agent → Orchestrator  ·  "
        f"**{mode_label}**"
    )

    try:
        df = get_data()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    profile = basic_profile(df)

    with st.sidebar:
        st.header("Controls")
        st.markdown("**Dataset snapshot**")
        st.metric("Customers", f"{profile['n_rows']:,}")
        st.metric("Churn rate", f"{profile['churn_rate_pct']}%")
        st.divider()
        filter_churn = st.selectbox("Filter list by actual churn label", ["All", "Yes", "No"])
        search = st.text_input("Search customer ID", placeholder="e.g. 7590-VHVEG")
        st.divider()
        st.markdown(
            """
            **Agent pipeline**
            1. Orchestrator receives lookup  
            2. Prediction Agent → probability + SHAP drivers  
            3. Communication Agent → explanation + offer  
            4. Orchestrator returns structured result  
            """
        )
        if ready:
            st.success("Trained model artefacts loaded.")
        else:
            st.warning("Run: python src/models/train.py")

    working = df.copy()
    if filter_churn != "All":
        working = working[working["Churn"] == filter_churn]
    if search.strip():
        working = working[working["customerID"].str.contains(search.strip(), case=False, na=False)]

    if working.empty:
        st.warning("No customers match the current filters.")
        st.stop()

    tab_lookup, tab_batch = st.tabs(["Customer lookup", "Sample overview"])

    with tab_lookup:
        col_sel, col_meta = st.columns([1, 1])
        with col_sel:
            customer_ids = working["customerID"].tolist()
            selected_id = st.selectbox("Select customer", customer_ids, index=0)
        row = df.loc[df["customerID"] == selected_id].iloc[0]

        with col_meta:
            st.markdown("**Customer profile**")
            meta_cols = st.columns(4)
            meta_cols[0].metric("Tenure (mo)", int(row["tenure"]))
            meta_cols[1].metric("Monthly $", f"{float(row['MonthlyCharges']):.2f}")
            meta_cols[2].metric("Contract", str(row["Contract"])[:12])
            meta_cols[3].metric("Actual churn", str(row["Churn"]))

        with st.expander("Full feature view", expanded=False):
            display_cols = [c for c in row.index if c not in ("ChurnBinary",)]
            st.dataframe(pd.DataFrame(row[display_cols]).T, use_container_width=True)

        if st.button("Run agent pipeline", type="primary", use_container_width=False):
            with st.spinner("Orchestrator coordinating Prediction and Communication agents..."):
                result = run_pipeline(row)
            st.session_state["last_result"] = result

        result = st.session_state.get("last_result")
        if result is not None and result.customer_id == selected_id:
            st.subheader("Pipeline output")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Churn probability", f"{result.churn_probability:.1%}")
            m2.markdown(
                f"**Risk band**  \n"
                f"<span style='color:{risk_color(result.risk_band)};font-size:1.4rem;font-weight:700'>"
                f"{result.risk_band}</span>",
                unsafe_allow_html=True,
            )
            m3.metric("Model", result.model_name or result.mode)
            m4.metric("Latency (s)", f"{result.latency_seconds:.3f}")

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("### Plain English explanation")
                st.markdown(result.explanation)
                st.markdown("### Top risk drivers (SHAP)")
                if result.top_drivers:
                    st.dataframe(pd.DataFrame(result.top_drivers), use_container_width=True, hide_index=True)
                else:
                    st.info("No drivers available.")
            with c2:
                st.markdown("### Recommended retention action")
                st.success(result.retention_offer)
                st.caption(f"Communication mode: {result.communication_mode}")
                st.markdown("### Agent execution log")
                for step in result.steps:
                    icon = "✅" if step.status == "complete" else ("⚠️" if step.status == "error" else "▶️")
                    st.markdown(f"{icon} **{step.agent}** ({step.status})  \n{step.summary}")
        elif result is not None:
            st.info("Select **Run agent pipeline** again for the newly selected customer.")
        else:
            st.info("Choose a customer and click **Run agent pipeline** to see score, explanation, and offer.")

    with tab_batch:
        st.markdown("### Sample of customers")
        sample_n = st.slider("Sample size", 5, 50, 15)
        sample = working.sample(n=min(sample_n, len(working)), random_state=42)
        preview_cols = [
            "customerID",
            "gender",
            "tenure",
            "Contract",
            "InternetService",
            "MonthlyCharges",
            "TechSupport",
            "Churn",
        ]
        st.dataframe(sample[preview_cols], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
