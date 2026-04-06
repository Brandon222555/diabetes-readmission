"""
app.py — Diabetes Readmission Risk Dashboard
=============================================
Clinical-grade Streamlit app for predicting 30-day readmission risk.

Usage:
    streamlit run app.py
"""

import os
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="Diabetes Readmission Risk",
    page_icon="🏥",
    layout="wide"
)

# ─────────────────────────────────────────────
# Load model
# ─────────────────────────────────────────────

@st.cache_resource
def load_models():
    model_dir = 'models'
    try:
        model        = joblib.load(os.path.join(model_dir, 'xgb_calibrated.pkl'))
        threshold    = joblib.load(os.path.join(model_dir, 'threshold.pkl'))
        feature_names = joblib.load(os.path.join(model_dir, 'feature_names.pkl'))
        return model, threshold, feature_names
    except FileNotFoundError:
        return None, None, None


model, threshold, feature_names = load_models()

# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────

st.title("Diabetes 30-Day Readmission Risk Predictor")
st.markdown(
    "Enter patient clinical information below to estimate the probability "
    "of hospital readmission within 30 days."
)
st.divider()

if model is None:
    st.error(
        "Models not found. Please run `python src/train.py` first to train the model."
    )
    st.stop()

# ─────────────────────────────────────────────
# Patient input form
# ─────────────────────────────────────────────

st.subheader("Patient information")

col1, col2, col3 = st.columns(3)

with col1:
    age           = st.slider("Age", 18, 100, 65, step=5)
    time_hosp     = st.slider("Days in hospital", 1, 14, 3)
    num_meds      = st.slider("Number of medications", 1, 50, 15)
    num_diag      = st.slider("Number of diagnoses", 1, 16, 7)

with col2:
    num_inpat     = st.slider("Prior inpatient visits (past year)", 0, 10, 1)
    num_outpat    = st.slider("Prior outpatient visits (past year)", 0, 20, 2)
    num_emer      = st.slider("Prior emergency visits (past year)", 0, 10, 0)
    num_proc      = st.slider("Number of procedures", 0, 10, 2)

with col3:
    a1c           = st.selectbox("A1C result", ['None', 'Norm', '>7', '>8'])
    insulin       = st.selectbox("Insulin", ['No', 'Steady', 'Up', 'Down'])
    diabetes_med  = st.selectbox("On diabetes medication?", ['Yes', 'No'])
    admission_type = st.selectbox("Admission type", ['Emergency', 'Urgent', 'Elective', 'Other'])

st.divider()

# ─────────────────────────────────────────────
# Build feature row
# ─────────────────────────────────────────────

def build_feature_row():
    a1c_map     = {'None': 0, 'Norm': 1, '>7': 2, '>8': 3}
    insulin_map = {'No': 0, 'Steady': 1, 'Up': 2, 'Down': 2}

    total_visits = num_inpat + num_outpat + num_emer

    row = {feat: 0 for feat in feature_names}

    # Fill known features
    known = {
        'age_num':           age,
        'time_in_hospital':  time_hosp,
        'num_medications':   num_meds,
        'num_diagnoses':     num_diag,
        'number_inpatient':  num_inpat,
        'number_outpatient': num_outpat,
        'number_emergency':  num_emer,
        'num_procedures':    num_proc,
        'A1Cresult':         a1c_map.get(a1c, 0),
        'insulin':           insulin_map.get(insulin, 0),
        'total_visits':      total_visits,
        'high_utilizer':     int(total_visits >= 3),
        'diabetesMed_Yes':   int(diabetes_med == 'Yes'),
        'admission_emergency': int(admission_type == 'Emergency'),
        'admission_urgent':    int(admission_type == 'Urgent'),
    }
    for k, v in known.items():
        if k in row:
            row[k] = v

    return pd.DataFrame([row])[feature_names]


# ─────────────────────────────────────────────
# Prediction
# ─────────────────────────────────────────────

if st.button("Predict readmission risk", type="primary"):
    X_input  = build_feature_row()
    proba    = model.predict_proba(X_input)[0][1]
    risk_pct = round(proba * 100, 1)
    high_risk = proba >= threshold

    st.subheader("Risk assessment")

    res_col1, res_col2, res_col3 = st.columns(3)
    with res_col1:
        st.metric("Readmission probability", f"{risk_pct}%")
    with res_col2:
        st.metric("Decision threshold", f"{round(threshold * 100, 1)}%")
    with res_col3:
        st.metric("Risk level", "HIGH" if high_risk else "LOW")

    if high_risk:
        st.error(
            f"HIGH RISK — This patient has a {risk_pct}% predicted probability "
            f"of readmission within 30 days. Consider enhanced discharge planning, "
            f"follow-up scheduling, and medication review."
        )
    else:
        st.success(
            f"LOW RISK — This patient has a {risk_pct}% predicted probability "
            f"of readmission within 30 days. Standard discharge protocol recommended."
        )

    # Risk gauge chart
    fig, ax = plt.subplots(figsize=(6, 1.2))
    ax.barh(['Risk'], [risk_pct], color='#E24B4A' if high_risk else '#1D9E75', height=0.5)
    ax.barh(['Risk'], [100 - risk_pct], left=[risk_pct],
            color='#F1EFE8', height=0.5)
    ax.axvline(threshold * 100, color='#888780', linewidth=1.5, linestyle='--')
    ax.set_xlim(0, 100)
    ax.set_xlabel('Readmission probability (%)')
    ax.set_title('Risk gauge (dashed line = clinical threshold)')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    st.pyplot(fig)
    plt.close()

    # SHAP explanation (if explainer available)
    explainer_path = 'models/shap_explainer.pkl'
    if os.path.exists(explainer_path):
        st.subheader("Why this prediction? (SHAP explanation)")
        try:
            import shap
            explainer  = joblib.load(explainer_path)
            shap_vals  = explainer.shap_values(X_input)

            top_features = sorted(
                zip(shap_vals[0], feature_names),
                key=lambda x: abs(x[0]), reverse=True
            )[:8]

            rows = []
            for val, feat in top_features:
                direction = "Increases risk" if val > 0 else "Decreases risk"
                rows.append({
                    'Feature': feat,
                    'Effect': direction,
                    'SHAP value': round(float(val), 4)
                })

            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        except Exception as e:
            st.info(f"Run src/explain.py to generate SHAP explainer. ({e})")
    else:
        st.info("Run `python src/explain.py` to enable per-patient SHAP explanations.")

# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────

st.divider()
st.caption(
    "This tool is for research and portfolio demonstration purposes only. "
    "It is not a medical device and should not be used for clinical decision-making. "
    "Dataset: UCI Diabetes 130-US Hospitals (1999–2008)."
)
