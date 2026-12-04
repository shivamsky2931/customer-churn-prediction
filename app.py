import joblib
import pandas as pd
import streamlit as st
from src.features import add_engineered_features

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")
st.title("Customer Churn Risk & Retention Scorer")
st.markdown("Predict customer churn probability and segment accounts into actionable retention tiers.")

@st.cache_resource
def load_model():
    return joblib.load("models/churn_pipeline.joblib")

model = load_model()

tab1, tab2 = st.tabs(["Single Customer Scorer", "Batch CSV Scoring"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        tenure_months = st.slider("Tenure (Months)", min_value=1, max_value=60, value=6)
        support_tickets = st.number_input("Support Tickets Raised", min_value=0, max_value=20, value=3)
        plan_type = st.selectbox("Subscription Plan", ["Basic", "Standard", "Pro"])
    with col2:
        monthly_spend_inr = st.number_input("Monthly Spend (INR)", min_value=199, max_value=5000, value=799, step=100)
        last_login_days = st.slider("Days Since Last Login", min_value=0, max_value=60, value=14)

    input_df = pd.DataFrame([{
        "tenure_months": tenure_months,
        "support_tickets": support_tickets,
        "monthly_spend_inr": monthly_spend_inr,
        "last_login_days": last_login_days,
        "plan_type": plan_type,
    }])
    featured = add_engineered_features(input_df)
    prob = float(model.predict_proba(featured)[0, 1])

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Churn Probability", f"{prob * 100:.1f}%")
    tier = "High Risk" if prob >= 0.70 else ("Medium Risk" if prob >= 0.35 else "Low Risk")
    m2.metric("Risk Tier", tier)
    action = (
        "Assign dedicated CS rep + offer 20% plan upgrade credit"
        if tier == "High Risk"
        else ("Send re-engagement workflow & ticket follow-up" if tier == "Medium Risk" else "Standard lifecycle nurture")
    )
    m3.info(f"**Recommended Action:** {action}")

with tab2:
    uploaded = st.file_uploader("Upload Customer CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        feat_batch = add_engineered_features(batch_df)
        cols = [c for c in feat_batch.columns if c not in ("customer_id", "churned")]
        probs = model.predict_proba(feat_batch[cols])[:, 1]
        batch_df["churn_probability"] = probs.round(4)
        batch_df["risk_tier"] = ["High Risk" if p >= 0.70 else ("Medium Risk" if p >= 0.35 else "Low Risk") for p in probs]
        st.dataframe(batch_df, use_container_width=True)
        st.download_button(
            "Download Scored CSV",
            data=batch_df.to_csv(index=False).encode("utf-8"),
            file_name="scored_customers.csv",
            mime="text/csv",
        )
