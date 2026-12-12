# PriorAuth-PFN

A Streamlit application for prior-authorization triage using payer-specific TabPFN models and an optional LangGraph/OpenAI agent.

## Features

- Generates synthetic Commercial and Medicare Part D claim data.
- Fits separate TabPFN classifier and regressor models for each payer.
- Predicts prior-authorization approval probability.
- Predicts 90-day prescription abandonment risk.
- Simulates chart-notes, step-therapy, and copay interventions.
- Uses LangGraph to decide when to call the scoring and intervention tools.

## Project Structure

```text
priorauth_pfn/
├── data/
│   ├── incoming_pa_queue.csv
│   ├── payer_a_commercial_claims.csv
│   └── payer_b_medicare_claims.csv
├── src/
│   ├── agent.py
│   ├── app.py
│   ├── generate_data.py
│   └── pfn_engine.py
├── requirements.txt.txt
└── README.md
```

## Requirements

- Windows PowerShell
- Python 3.10
- A TabPFN account and API key for real model inference
- An OpenAI API key only for the LangGraph agent tab

## Setup

From the project directory:

```powershell
cd "C:\Users\harip\OneDrive\Desktop\priorauth_pfn"
py -3.10 -m venv .venv-1
& '.\.venv-1\Scripts\Activate.ps1'
python -m pip install -r requirements.txt.txt
```

## Configure API Keys

Set keys for the current PowerShell session only. Do not commit real keys to source control.

```powershell
$env:TABPFN_TOKEN = "your-tabpfn-api-key"
$env:OPENAI_API_KEY = "your-openai-api-key"
```

- `TABPFN_TOKEN` is required for TabPFN inference.
- `OPENAI_API_KEY` is required only for the Full LangGraph Agent Triage tab.

If you use a `.env` file, keep it untracked and use a secret manager for production.

## Generate Claim Data

```powershell
python src\generate_data.py
```

This creates:

- `data/payer_a_commercial_claims.csv`: 250 Commercial historical claims
- `data/payer_b_medicare_claims.csv`: 200 Medicare Part D historical claims
- `data/incoming_pa_queue.csv`: 15 pending claims

## Run the Streamlit App

```powershell
& '.\.venv-1\Scripts\Activate.ps1'
python -m streamlit run src/app.py
```

Open:

```text
http://localhost:8501
```

Health check:

```text
http://localhost:8501/_stcore/health
```

## Test the Streamlit UI

### 1. Patient Selection

- Select a patient in the left sidebar.
- Confirm the Patient Claim Snapshot contains the selected claim fields.
- Confirm `COM_` patients use the Commercial payer model.
- Confirm `MED_` patients use the Medicare Part D payer model.

### 2. Baseline Predictions

Open the `What-If Simulator (Offline)` tab.

Verify that the UI displays:

- PA approval odds
- 90-day abandonment risk
- payer model status
- TabPFN inference latency

If TabPFN is not authenticated, the direct simulation tab displays setup information.

### 3. Intervention Simulation

Change:

- `Chart Notes Attached` to `1`
- `Prior Step Therapies Tried` to `2` or `3`
- `Monthly Copay` to a lower value such as `$35`

Verify that:

- simulated approval odds change
- approval lift changes
- simulated abandonment risk changes
- the baseline-versus-intervention chart updates

All probabilities should remain between `0` and `1`.

### 4. Payer Switching

- Select a Commercial patient, then a Medicare Part D patient.
- Confirm the active payer model changes.
- Confirm repeated use reports `ALREADY FITTED`.
- Use `Reset Payer Model` to test refitting.

### 5. LangGraph Agent Triage

Open `Full LangGraph Agent Triage`, then click `Run Autonomous Agent Triage`.

Verify that:

- the agent calls `score_prior_authorization` for the selected patient
- the agent calls `simulate_what_if_intervention` when high denial or abandonment risk warrants it
- tool JSON appears in the execution trace
- the final answer provides a triage decision and action note

## Direct Python Test

Run a real TabPFN fit and prediction check:

```powershell
python -c "import pandas as pd; from src.pfn_engine import PayerTabPFNEngine; h=pd.read_csv('data/payer_a_commercial_claims.csv'); q=pd.read_csv('data/incoming_pa_queue.csv').head(1); e=PayerTabPFNEngine(device='cpu'); e.fit('Commercial', h); print(e.predict_patient_pa(q)); print(e.simulate_intervention(q, {'has_chart_notes_attached':1, 'prior_step_therapies_tried':2, 'estimated_monthly_copay_usd':35}))"
```

## Syntax and Import Checks

```powershell
python -m compileall -q src
python -c "import streamlit, tabpfn, langgraph, langchain_openai, plotly; print('All app imports ok')"
```

## Troubleshooting

### Missing TabPFN package

```powershell
python -m pip install -r requirements.txt.txt
python -c "import tabpfn; print(tabpfn.__version__)"
```

### TabPFN is not authenticated

Set `TABPFN_TOKEN` in the terminal, then restart Streamlit:

```powershell
$env:TABPFN_TOKEN = "your-tabpfn-api-key"
python -m streamlit run src/app.py
```

### Missing queue or claim data

Generate the data before starting the app:

```powershell
python src\generate_data.py
```

### OpenAI agent failure

Set `OPENAI_API_KEY` in the terminal before restarting Streamlit:

```powershell
$env:OPENAI_API_KEY = "your-openai-api-key"
python -m streamlit run src/app.py
```

### Port already in use

Start Streamlit on another port:

```powershell
python -m streamlit run src/app.py --server.port 8502
```
