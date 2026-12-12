import json
import pandas as pd
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from src.pfn_engine import PayerTabPFNEngine

engine = PayerTabPFNEngine(device="cpu")
PAYER_FILES = {
    "Commercial": "data/payer_a_commercial_claims.csv",
    "Medicare_PartD": "data/payer_b_medicare_claims.csv",
}


def _load_payer(payer: str) -> None:
    if engine.active_payer != payer:
        engine.fit(payer, pd.read_csv(PAYER_FILES[payer]))

@tool
def score_prior_authorization(patient_id: str) -> str:
    """
    Retrieve a pending patient from incoming_pa_queue.csv, load the matching payer's
    model, and return the PA approval probability,
    90-day abandonment risk, and top feature drivers.
    """
    queue_df = pd.read_csv("data/incoming_pa_queue.csv")
    match = queue_df[queue_df["patient_id"] == patient_id]
    if match.empty:
        return json.dumps({"error": f"Patient {patient_id} not found."})

    payer = match.iloc[0]["payer_plan"]
    _load_payer(payer)

    res = engine.predict_patient_pa(match)
    res["patient_record"] = match.iloc[0].to_dict()
    return json.dumps(res)

@tool
def simulate_what_if_intervention(
    patient_id: str,
    has_chart_notes_attached: int | None = None,
    prior_step_therapies_tried: int | None = None,
    estimated_monthly_copay_usd: float | None = None,
) -> str:
    """
    Run a counterfactual TabPFN simulation to measure how attaching chart notes
    (1), documenting additional step therapies (e.g., 2), or lowering copay via a bridge/copay
    card (e.g., 35.0) changes approval probability and abandonment risk.
    """
    queue_df = pd.read_csv("data/incoming_pa_queue.csv")
    match = queue_df[queue_df["patient_id"] == patient_id]
    if match.empty:
        return json.dumps({"error": f"Patient {patient_id} not found."})

    payer = match.iloc[0]["payer_plan"]
    _load_payer(payer)

    overrides = {}
    if has_chart_notes_attached is not None:
        overrides["has_chart_notes_attached"] = has_chart_notes_attached
    if prior_step_therapies_tried is not None:
        overrides["prior_step_therapies_tried"] = prior_step_therapies_tried
    if estimated_monthly_copay_usd is not None:
        overrides["estimated_monthly_copay_usd"] = estimated_monthly_copay_usd

    sim = engine.simulate_intervention(match, overrides)
    return json.dumps(sim)

def build_pa_agent():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    return create_react_agent(
        llm,
        tools=[score_prior_authorization, simulate_what_if_intervention],
        prompt=(
            "You are an autonomous Clinical Pharmacy Prior Authorization Triage Agent.\n"
            "Follow this exact 3-step protocol for every patient:\n"
            "1. Call `score_prior_authorization` to get the baseline approval and abandonment predictions.\n"
            "2. If `approval_prob < 0.55` OR `abandonment_risk > 0.55`, "
            "call `simulate_what_if_intervention` to test concrete fixes (e.g., setting "
            "`has_chart_notes_attached=1`, `prior_step_therapies_tried=2`, or `estimated_monthly_copay_usd=35.0`).\n"
            "3. Output a structured triage decision (`AUTO_SUBMIT`, `HOLD_FOR_CLINICAL_ADDENDUM`, or "
            "`ENROLL_COPAY_ASSISTANCE`) and draft "
            "a concise action note for the care coordinator."
        ),
    )

if __name__ == "__main__":
    agent = build_pa_agent()
    query = "Triage patient COM_1001 and COM_1002. Show me if any interventions can rescue high-risk cases."
    result = agent.invoke({"messages": [("user", query)]})
    print(result["messages"][-1].content)
