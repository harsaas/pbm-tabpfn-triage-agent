import json
import time
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.pfn_engine import PayerTabPFNEngine

st.set_page_config(page_title="PriorAuth-PFN | Tabular Agent", layout="wide")

PAYER_FILES = {
    "Commercial": "data/payer_a_commercial_claims.csv",
    "Medicare_PartD": "data/payer_b_medicare_claims.csv",
}

# Persist the TabPFN engine across Streamlit reruns.
if "engine" not in st.session_state:
    st.session_state.engine = PayerTabPFNEngine(device="cpu")

engine: PayerTabPFNEngine = st.session_state.engine

def ensure_payer_model(payer: str) -> tuple[bool, float]:
    """Fit payer models only when the active payer changes."""
    if engine.active_payer == payer:
        return True, 0.0

    t0 = time.perf_counter()
    claims = pd.read_csv(PAYER_FILES[payer])
    engine.fit(payer, claims)
    fit_ms = round((time.perf_counter() - t0) * 1000, 2)
    return False, fit_ms

# --- Header ---
st.title("PriorAuth-PFN: Tabular Foundation Model Agent")
st.caption(
    "Prior Authorization and copay abandonment triage powered by TabPFN and LangGraph"
)

# --- Load Queue ---
try:
    queue_df = pd.read_csv("data/incoming_pa_queue.csv")
except FileNotFoundError:
    st.error("Missing `data/incoming_pa_queue.csv`. Run `python src/generate_data.py` first.")
    st.stop()

# --- Sidebar: Patient Selection & Cache Status ---
with st.sidebar:
    st.header("1. Incoming PA Queue")
    selected_id = st.selectbox("Select Pending Patient", queue_df["patient_id"].tolist())
    patient_row = queue_df[queue_df["patient_id"] == selected_id]
    patient_dict = patient_row.iloc[0].to_dict()

    st.markdown("**Active Payer Model**")
    st.info(f"Loaded Payer Context: **{engine.active_payer or 'None (Not Fitted)'}**")

    if st.button("Reset Payer Model", width="stretch"):
        engine.active_payer = None
        st.rerun()

# --- Main Layout ---
col_patient, col_results = st.columns([1, 2], gap="large")

with col_patient:
    st.subheader("Patient Claim Snapshot")
    display_df = pd.DataFrame(
        {"Field": list(patient_dict.keys()), "Value": [str(v) for v in patient_dict.values()]}
    )
    st.dataframe(display_df, hide_index=True, width="stretch")

with col_results:
    tab_direct, tab_agent = st.tabs(
        ["What-If Simulator (Offline)", "Full LangGraph Agent Triage"]
    )

    # =========================================================================
    # TAB 1: Direct TabPFN Counterfactual Playground (No API Key)
    # =========================================================================
    with tab_direct:
        payer = patient_dict["payer_plan"]
        try:
            model_hit, fit_ms = ensure_payer_model(payer)
        except Exception as exc:
            st.error("TabPFN is not ready for local inference.")
            st.info(
                "Accept the TabPFN license and configure the API key, then restart the app.\n\n"
                f"Details: {exc}"
            )
            st.stop()

        t0 = time.perf_counter()
        baseline = engine.predict_patient_pa(patient_row)
        infer_ms = round((time.perf_counter() - t0) * 1000, 2)

        # Telemetry & KPI Row
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("PA Approval Odds", f"{baseline['approval_prob'] * 100:.1f}%", baseline["decision"])
        m2.metric("90-Day Abandon Risk", f"{baseline['abandonment_risk'] * 100:.1f}%")
        m3.metric(
            "Payer Model Status",
            "ALREADY FITTED" if model_hit else "JUST FITTED",
            f"{fit_ms} ms fit" if not model_hit else "0.0 ms rebuild",
        )
        m4.metric("TabPFN Inference", f"{infer_ms} ms")

        st.divider()
        st.subheader("Counterfactual Intervention Simulator (`simulate_intervention`)")
        st.caption("Adjust clinical or financial variables below to test live lift against the active payer model:")

        c1, c2, c3 = st.columns(3)
        new_notes = c1.selectbox(
            "Chart Notes Attached",
            options=[0, 1],
            index=int(patient_dict["has_chart_notes_attached"]),
        )
        new_steps = c2.slider(
            "Prior Step Therapies Tried",
            min_value=0,
            max_value=3,
            value=int(patient_dict["prior_step_therapies_tried"]),
        )
        new_copay = c3.slider(
            "Monthly Copay ($ USD)",
            min_value=15.0,
            max_value=950.0,
            value=float(patient_dict["estimated_monthly_copay_usd"]),
            step=10.0,
        )

        overrides = {
            "has_chart_notes_attached": new_notes,
            "prior_step_therapies_tried": new_steps,
            "estimated_monthly_copay_usd": new_copay,
        }

        t_sim = time.perf_counter()
        sim = engine.simulate_intervention(patient_row, overrides)
        sim_ms = round((time.perf_counter() - t_sim) * 1000, 2)

        s1, s2, s3 = st.columns(3)
        s1.metric(
            "Simulated Approval Odds",
            f"{sim['new_approval_prob'] * 100:.1f}%",
            f"{sim['approval_lift'] * 100:+.1f}% lift",
        )
        abandon_delta = sim["new_abandonment_risk"] - baseline["abandonment_risk"]
        s2.metric(
            "Simulated Abandon Risk",
            f"{sim['new_abandonment_risk'] * 100:.1f}%",
            f"{abandon_delta * 100:+.1f}%",
            delta_color="inverse",
        )
        s3.metric("Simulation Latency", f"{sim_ms} ms")

        # Visual Before vs. After Comparison Chart
        fig = go.Figure(
            data=[
                go.Bar(
                    name="Baseline",
                    x=["PA Approval Probability", "90-Day Abandonment Risk"],
                    y=[baseline["approval_prob"], baseline["abandonment_risk"]],
                    marker_color="#64748b",
                ),
                go.Bar(
                    name="After Intervention",
                    x=["PA Approval Probability", "90-Day Abandonment Risk"],
                    y=[sim["new_approval_prob"], sim["new_abandonment_risk"]],
                    marker_color="#0ea5e9",
                ),
            ]
        )
        fig.update_layout(
            barmode="group",
            yaxis_range=[0, 1],
            height=300,
            margin=dict(l=20, r=20, t=30, b=20),
            title="Baseline vs. Simulated Intervention Outcome",
        )
        st.plotly_chart(fig, width="stretch")

    # =========================================================================
    # TAB 2: Full Autonomous LangGraph Agent Loop (Requires OPENAI_API_KEY)
    # =========================================================================
    with tab_agent:
        st.write(
            "Runs the 2-tool LangGraph agent (`score_prior_authorization` -> `simulate_what_if_intervention`) "
            "to autonomously diagnose denial risk, test fixes, and draft a clinical triage action."
        )
        if st.button("🚀 Run Autonomous Agent Triage", type="primary"):
            try:
                from src.agent import build_pa_agent

                with st.spinner("Agent evaluating claim and running TabPFN tools..."):
                    agent = build_pa_agent()
                    response = agent.invoke(
                        {
                            "messages": [
                                (
                                    "user",
                                    f"Triage patient {selected_id} and test interventions if needed.",
                                )
                            ]
                        }
                    )

                st.subheader("Tool Execution Trace")
                for msg in response["messages"]:
                    if msg.type == "tool":
                        with st.expander(f"Tool Call Output: `{msg.name}`", expanded=True):
                            st.json(json.loads(msg.content))

                st.subheader("Final Agent Triage Recommendation")
                st.markdown(response["messages"][-1].content)
            except Exception as exc:
                st.error(f"Agent execution failed: {exc}")
                st.info("Ensure `OPENAI_API_KEY` is exported in your terminal before running Tab 2.")
