import numpy as np
import pandas as pd
from tabpfn import TabPFNClassifier, TabPFNRegressor

FEATURE_COLS = [
    "age",
    "diagnosis_code",
    "prescriber_specialty",
    "formulary_tier",
    "prior_step_therapies_tried",
    "biomarker_severity_score",
    "days_since_diagnosis",
    "estimated_monthly_copay_usd",
    "has_chart_notes_attached",
]


class PayerTabPFNEngine:
    def __init__(self, device: str = "cpu"):
        self.classifier = TabPFNClassifier(device=device)
        self.regressor = TabPFNRegressor(device=device)
        self.active_payer = None

    def fit(self, payer_name: str, historical_claims: pd.DataFrame) -> None:
        required = set(FEATURE_COLS) | {"pa_approved", "abandonment_risk_score"}
        missing = sorted(required - set(historical_claims.columns))
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(missing)}")

        features = historical_claims[FEATURE_COLS]
        self.classifier.fit(features, historical_claims["pa_approved"])
        self.regressor.fit(features, historical_claims["abandonment_risk_score"])
        self.active_payer = payer_name

    def predict_patient_pa(self, patient_row: pd.DataFrame) -> dict:
        features = self._prepare(patient_row)
        approval_prob = self._approval_probability(features)
        abandonment_risk = float(np.clip(self.regressor.predict(features)[0], 0.0, 1.0))

        return {
            "payer_plan": self.active_payer,
            "approval_prob": round(approval_prob, 3),
            "decision": "APPROVE" if approval_prob >= 0.5 else "HIGH_DENIAL_RISK",
            "abandonment_risk": round(abandonment_risk, 3),
        }

    def simulate_intervention(self, patient_row: pd.DataFrame, overrides: dict) -> dict:
        before = self._prepare(patient_row)
        after = before.assign(
            **{key: value for key, value in overrides.items() if key in FEATURE_COLS}
        )

        before_prob = self._approval_probability(before)
        after_prob = self._approval_probability(after)
        abandonment_risk = float(np.clip(self.regressor.predict(after)[0], 0.0, 1.0))

        return {
            "new_approval_prob": round(after_prob, 3),
            "approval_lift": round(after_prob - before_prob, 3),
            "new_abandonment_risk": round(abandonment_risk, 3),
        }

    def _prepare(self, patient_row: pd.DataFrame) -> pd.DataFrame:
        """Select and copy only the required feature columns."""
        return patient_row[FEATURE_COLS].copy()

    def _approval_probability(self, features: pd.DataFrame) -> float:
        """Return the probability of class 1 (approved)."""
        return float(self.classifier.predict_proba(features)[0, 1])