"""Streamlit churn prediction dashboard.

Run: `streamlit run app.py`
"""
from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data import CATEGORICAL_COLS, NUMERIC_COLS, TARGET_COL, load_data

MODEL_PATH = os.path.join("models", "best_model.joblib")
METRICS_PATH = os.path.join("models", "metrics.json")

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📉", layout="wide",
)


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    if not os.path.exists(METRICS_PATH):
        return None
    with open(METRICS_PATH) as f:
        return json.load(f)


@st.cache_data
def load_df():
    return load_data()


def gauge(prob: float) -> go.Figure:
    color = "#2ecc71" if prob < 0.33 else "#f1c40f" if prob < 0.66 else "#e74c3c"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={"suffix": "%", "font": {"size": 44}},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": color},
            "steps": [
                {"range": [0, 33], "color": "#eafaf1"},
                {"range": [33, 66], "color": "#fef9e7"},
                {"range": [66, 100], "color": "#fdedec"},
            ],
            "threshold": {"line": {"color": "black", "width": 3},
                          "thickness": 0.8, "value": 50},
        },
        title={"text": "Churn Probability"},
    ))
    fig.update_layout(height=320, margin=dict(l=20, r=20, t=40, b=10))
    return fig


def predict_page(bundle, df: pd.DataFrame):
    st.header("Predict Churn for a Customer")
    if bundle is None:
        st.warning("No trained model found. Run `python train.py` first.")
        return

    pipe = bundle["pipeline"]
    sample = df.iloc[0]

    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Demographics")
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior = st.selectbox("Senior Citizen", [0, 1])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
        with c2:
            st.subheader("Services")
            phone = st.selectbox("Phone Service", ["Yes", "No"])
            multi = st.selectbox("Multiple Lines",
                                 ["Yes", "No", "No phone service"])
            internet = st.selectbox("Internet Service",
                                    ["DSL", "Fiber optic", "No"])
            online_sec = st.selectbox("Online Security",
                                      ["Yes", "No", "No internet service"])
            online_bak = st.selectbox("Online Backup",
                                      ["Yes", "No", "No internet service"])
            device = st.selectbox("Device Protection",
                                  ["Yes", "No", "No internet service"])
            tech = st.selectbox("Tech Support",
                                ["Yes", "No", "No internet service"])
            stream_tv = st.selectbox("Streaming TV",
                                     ["Yes", "No", "No internet service"])
            stream_mov = st.selectbox("Streaming Movies",
                                      ["Yes", "No", "No internet service"])
        with c3:
            st.subheader("Account")
            contract = st.selectbox("Contract",
                                    ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            pay = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check",
                "Bank transfer (automatic)", "Credit card (automatic)",
            ])
            monthly = st.number_input("Monthly Charges ($)",
                                      0.0, 250.0, 70.0, step=1.0)
            total = st.number_input("Total Charges ($)",
                                    0.0, 20000.0, float(monthly * max(tenure, 1)),
                                    step=10.0)

        submitted = st.form_submit_button("Predict Churn", type="primary",
                                          use_container_width=True)

    if not submitted:
        return

    row = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": senior, "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
        "MultipleLines": multi, "InternetService": internet,
        "OnlineSecurity": online_sec, "OnlineBackup": online_bak,
        "DeviceProtection": device, "TechSupport": tech,
        "StreamingTV": stream_tv, "StreamingMovies": stream_mov,
        "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": pay, "MonthlyCharges": monthly,
        "TotalCharges": total,
    }])[NUMERIC_COLS + CATEGORICAL_COLS]

    prob = float(pipe.predict_proba(row)[0, 1])
    pred = int(prob >= 0.5)

    left, right = st.columns([1, 1])
    with left:
        st.plotly_chart(gauge(prob), use_container_width=True)
    with right:
        st.metric("Prediction", "WILL CHURN" if pred else "WILL STAY",
                  delta=f"{prob*100:.1f}% probability",
                  delta_color="inverse" if pred else "normal")
        st.markdown("### Risk Factors")
        risks = []
        if contract == "Month-to-month":
            risks.append("Month-to-month contract (high risk)")
        if tenure < 12:
            risks.append(f"Low tenure ({tenure} months)")
        if internet == "Fiber optic":
            risks.append("Fiber optic users churn more")
        if pay == "Electronic check":
            risks.append("Electronic check payment correlates with churn")
        if online_sec == "No" or tech == "No":
            risks.append("No security / tech support add-ons")
        if monthly > 80:
            risks.append(f"High monthly charges (${monthly:.0f})")
        if not risks:
            st.success("Low risk profile.")
        else:
            for r in risks:
                st.write(f"- {r}")


def explore_page(df: pd.DataFrame):
    st.header("Dataset Exploration")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{len(df):,}")
    c2.metric("Churn Rate", f"{(df[TARGET_COL] == 'Yes').mean()*100:.1f}%")
    c3.metric("Avg Tenure", f"{df['tenure'].mean():.1f} mo")
    c4.metric("Avg Monthly", f"${df['MonthlyCharges'].mean():.2f}")

    st.subheader("Churn by Category")
    cats = ["Contract", "InternetService", "PaymentMethod",
            "OnlineSecurity", "TechSupport", "PaperlessBilling"]
    pick = st.selectbox("Group by", cats)
    grp = (df.groupby(pick)[TARGET_COL]
             .apply(lambda s: (s == "Yes").mean())
             .reset_index(name="churn_rate"))
    fig = px.bar(grp, x=pick, y="churn_rate", text=grp["churn_rate"]
                 .apply(lambda v: f"{v*100:.1f}%"))
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Numeric Distributions by Churn")
    num = st.selectbox("Numeric feature",
                       ["tenure", "MonthlyCharges", "TotalCharges"])
    fig2 = px.histogram(df, x=num, color=TARGET_COL, barmode="overlay",
                        nbins=40, opacity=0.7)
    st.plotly_chart(fig2, use_container_width=True)

    with st.expander("Show raw data sample"):
        st.dataframe(df.head(200))


def metrics_page(metrics: dict | None):
    st.header("Model Performance")
    if metrics is None:
        st.warning("No metrics found. Run `python train.py` first.")
        return

    st.write(f"**Best model:** `{metrics['best_model']}` "
             f"| Train rows: {metrics['n_train']:,} "
             f"| Test rows: {metrics['n_test']:,}")

    rows = []
    for m in metrics["models"]:
        rows.append({
            "Model": m["name"], "CV F1": m["cv_f1"],
            "Test F1": m["test_f1"], "Precision": m["precision"],
            "Recall": m["recall"], "ROC-AUC": m["roc_auc"],
        })
    st.dataframe(pd.DataFrame(rows).style.format({
        "CV F1": "{:.4f}", "Test F1": "{:.4f}",
        "Precision": "{:.4f}", "Recall": "{:.4f}", "ROC-AUC": "{:.4f}",
    }), use_container_width=True)

    for m in metrics["models"]:
        with st.expander(f"{m['name']} — confusion matrix + params"):
            cm = np.array(m["confusion"])
            cm_fig = px.imshow(
                cm, text_auto=True, color_continuous_scale="Blues",
                labels=dict(x="Predicted", y="Actual"),
                x=["Stay", "Churn"], y=["Stay", "Churn"],
            )
            st.plotly_chart(cm_fig, use_container_width=True)
            st.json(m["best_params"])


def batch_page(bundle):
    st.header("Batch Prediction (CSV upload)")
    if bundle is None:
        st.warning("No trained model. Run `python train.py` first.")
        return
    pipe = bundle["pipeline"]
    feats = bundle["feature_order"]
    up = st.file_uploader("Upload CSV with customer feature columns",
                          type=["csv"])
    if up is None:
        st.caption(f"Expected columns: {', '.join(feats)}")
        return
    df = pd.read_csv(up)
    miss = [c for c in feats if c not in df.columns]
    if miss:
        st.error(f"Missing columns: {miss}")
        return
    X = df[feats].copy()
    X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")
    X = X.dropna()
    df = df.loc[X.index]
    proba = pipe.predict_proba(X)[:, 1]
    df["churn_probability"] = proba.round(4)
    df["churn_prediction"] = (proba >= 0.5).astype(int)
    st.success(f"Scored {len(df)} rows. "
               f"Predicted churn: {df['churn_prediction'].sum()}")
    st.dataframe(df.head(500))
    st.download_button("Download predictions", df.to_csv(index=False),
                       "churn_predictions.csv", "text/csv")


def main():
    st.title("📉 Customer Churn Prediction")
    st.caption("XGBoost + Random Forest pipeline | "
               "Real-time scoring via Streamlit")

    bundle = load_model()
    metrics = load_metrics()
    df = load_df()

    page = st.sidebar.radio("Navigate", [
        "Predict (single)", "Batch Predict", "Explore Data", "Model Metrics",
    ])
    st.sidebar.markdown("---")
    if metrics:
        best = next(m for m in metrics["models"]
                    if m["name"] == metrics["best_model"])
        st.sidebar.metric("Best Test F1", f"{best['test_f1']:.4f}")
        st.sidebar.metric("ROC-AUC", f"{best['roc_auc']:.4f}")
    else:
        st.sidebar.info("Train model: `python train.py`")

    if page == "Predict (single)":
        predict_page(bundle, df)
    elif page == "Batch Predict":
        batch_page(bundle)
    elif page == "Explore Data":
        explore_page(df)
    else:
        metrics_page(metrics)


if __name__ == "__main__":
    main()
