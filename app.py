from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "churn_pipeline.joblib"
METRICS_PATH = ROOT / "model_metrics.json"

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="centered")
st.title("📉 Customer Churn Prediction")
st.write("Estimate churn risk from a small set of customer account attributes.")
if not MODEL_PATH.exists():
    st.error("Model file not found. Download the dataset, then run `python model.py` first.")
    st.stop()

model = joblib.load(MODEL_PATH)
with st.form("churn_form"):
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly = st.number_input("Monthly charges", min_value=0.0, max_value=200.0, value=70.0, step=1.0)
    total = st.number_input("Total charges", min_value=0.0, max_value=10000.0, value=float(tenure * monthly), step=10.0)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    payment = st.selectbox("Payment method", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    submitted = st.form_submit_button("Predict churn risk")

if submitted:
    row = pd.DataFrame([{
        "tenure": tenure, "MonthlyCharges": monthly, "TotalCharges": total,
        "Contract": contract, "PaymentMethod": payment
    }])
    probability = float(model.predict_proba(row)[0, 1])
    if probability >= 0.65:
        level, colour, advice = "HIGH", "🔴", "Prioritise a retention call and review contract/value concerns."
    elif probability >= 0.35:
        level, colour, advice = "MEDIUM", "🟠", "Monitor engagement and consider a targeted retention offer."
    else:
        level, colour, advice = "LOW", "🟢", "Continue normal customer engagement."
    st.metric("Predicted churn probability", f"{probability:.1%}")
    st.subheader(f"{colour} {level} RISK")
    st.write(advice)
    st.caption("This is a portfolio demonstration, not a production decision system. Validate thresholds and fairness before real use.")

if METRICS_PATH.exists():
    with st.expander("Model evaluation (held-out test set)"):
        st.json(json.loads(METRICS_PATH.read_text()))
