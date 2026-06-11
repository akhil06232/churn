"""Synthetic telco churn data generator.

Mimics IBM Telco Customer Churn schema. If `data/churn.csv` exists,
that file is used instead so you can drop in the real dataset.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

DATA_PATH = os.path.join("data", "churn.csv")

CATEGORICAL_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
NUMERIC_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
TARGET_COL = "Churn"


def _synthesize(n: int = 7000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    def pick(opts, p=None):
        return rng.choice(opts, size=n, p=p)

    gender = pick(["Male", "Female"])
    senior = rng.binomial(1, 0.16, n)
    partner = pick(["Yes", "No"], p=[0.48, 0.52])
    dependents = pick(["Yes", "No"], p=[0.30, 0.70])
    tenure = rng.integers(0, 73, n)
    phone = pick(["Yes", "No"], p=[0.90, 0.10])
    multi = np.where(phone == "No", "No phone service",
                     pick(["Yes", "No"], p=[0.42, 0.58]))
    internet = pick(["DSL", "Fiber optic", "No"], p=[0.34, 0.44, 0.22])

    def srv(prob_yes):
        out = pick(["Yes", "No"], p=[prob_yes, 1 - prob_yes])
        return np.where(internet == "No", "No internet service", out)

    online_sec = srv(0.35)
    online_bak = srv(0.45)
    device = srv(0.45)
    tech = srv(0.35)
    stream_tv = srv(0.50)
    stream_mov = srv(0.50)
    contract = pick(["Month-to-month", "One year", "Two year"],
                    p=[0.55, 0.21, 0.24])
    paperless = pick(["Yes", "No"], p=[0.60, 0.40])
    pay = pick(["Electronic check", "Mailed check",
                "Bank transfer (automatic)", "Credit card (automatic)"],
               p=[0.34, 0.23, 0.22, 0.21])

    base_charge = np.where(internet == "Fiber optic", 70.0,
                  np.where(internet == "DSL", 45.0, 20.0))
    addon = (
        (online_sec == "Yes").astype(float) * 5
        + (online_bak == "Yes").astype(float) * 5
        + (device == "Yes").astype(float) * 5
        + (tech == "Yes").astype(float) * 5
        + (stream_tv == "Yes").astype(float) * 10
        + (stream_mov == "Yes").astype(float) * 10
    )
    monthly = np.clip(base_charge + addon + rng.normal(0, 4, n), 18, 120)
    total = np.clip(monthly * tenure + rng.normal(0, 30, n), 0, None)

    # Churn risk model — higher for short tenure, month-to-month, fiber,
    # electronic check, no add-ons. Mirrors known telco patterns.
    z = (
        -1.6
        + 1.4 * (contract == "Month-to-month")
        - 0.9 * (contract == "Two year")
        + 0.6 * (internet == "Fiber optic")
        - 0.5 * (online_sec == "Yes")
        - 0.4 * (tech == "Yes")
        + 0.4 * (paperless == "Yes")
        + 0.5 * (pay == "Electronic check")
        - 0.04 * tenure
        + 0.012 * (monthly - 65)
        + 0.3 * senior
        - 0.2 * (partner == "Yes")
    )
    p_churn = 1 / (1 + np.exp(-z))
    churn = (rng.random(n) < p_churn).astype(int)

    df = pd.DataFrame({
        "customerID": [f"C{1000 + i}" for i in range(n)],
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multi,
        "InternetService": internet,
        "OnlineSecurity": online_sec,
        "OnlineBackup": online_bak,
        "DeviceProtection": device,
        "TechSupport": tech,
        "StreamingTV": stream_tv,
        "StreamingMovies": stream_mov,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": pay,
        "MonthlyCharges": monthly.round(2),
        "TotalCharges": total.round(2),
        TARGET_COL: np.where(churn == 1, "Yes", "No"),
    })
    return df


def load_data() -> pd.DataFrame:
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df = df.dropna(subset=["TotalCharges"]).reset_index(drop=True)
        return df
    os.makedirs("data", exist_ok=True)
    df = _synthesize()
    df.to_csv(DATA_PATH, index=False)
    return df


if __name__ == "__main__":
    df = load_data()
    print(df.shape)
    print(df[TARGET_COL].value_counts(normalize=True))
