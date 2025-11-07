import streamlit as st
import pandas as pd
import numpy as np
import pickle, json
from pathlib import Path

# ---------------- Load Saved Artifacts ----------------
p = Path(".")

def load_pickle(filename):
    with open(filename, "rb") as f:
        return pickle.load(f)

model = load_pickle(p / "loan_model.pkl")
scaler = load_pickle(p / "scaler.pkl")
label_encoders = load_pickle(p / "label_encoders.pkl")
feature_columns = load_pickle(p / "feature_columns.pkl")
means = load_pickle(p / "means.pkl")
threshold = load_pickle(p / "threshold.pkl")

metrics_path = p / "metrics.json"
metrics = json.load(open(metrics_path)) if metrics_path.exists() else {}

# ---------------- Streamlit UI ----------------
st.set_page_config(page_title="Loan Default Risk Prediction", layout="wide")
st.title("💰 Loan Default Risk Prediction (Optimized Model v2)")
st.markdown("""
This app uses a **logistic regression model with SMOTE and threshold tuning**
to predict whether a loan applicant is **likely to default or repay**.
""")

# ---------------- Sidebar Model Metrics ----------------
st.sidebar.header("📊 Model Performance")
st.sidebar.metric("Accuracy", f"{metrics.get('test_accuracy', 0):.3f}")
st.sidebar.metric("Precision", f"{metrics.get('test_precision', 0):.3f}")
st.sidebar.metric("Recall", f"{metrics.get('test_recall', 0):.3f}")
st.sidebar.metric("F1 Score", f"{metrics.get('test_f1', 0):.3f}")
st.sidebar.metric("ROC-AUC", f"{metrics.get('test_roc_auc', 0):.3f}")
st.sidebar.metric("Optimal Threshold", f"{metrics.get('optimal_threshold', 0):.3f}")

# ---------------- Show model visuals ----------------
st.sidebar.markdown("### 📈 Visualizations")
if (p / "reports/roc_curve.png").exists():
    st.sidebar.image("reports/roc_curve.png", caption="ROC Curve")
if (p / "reports/precision_recall_curve.png").exists():
    st.sidebar.image("reports/precision_recall_curve.png", caption="Precision-Recall Curve")

# ---------------- User Input Section ----------------
st.subheader("🧾 Applicant Information")

age = st.number_input("Applicant Age", 18, 100, 30)
income = st.number_input("Annual Income (₹)", 10000, 2000000, 50000)
loan_amount = st.number_input("Loan Amount (₹)", 1000, 1000000, 20000)
loan_term = st.number_input("Loan Term (months)", 6, 360, 24)
months_employed = st.number_input("Months Employed", 0, 600, 12)

def safe_choices(col):
    le = label_encoders.get(col)
    return list(le.classes_) if le else ["Unknown"]

education = st.selectbox("Education", safe_choices("Education"))
employment_type = st.selectbox("Employment Type", safe_choices("EmploymentType"))
marital_status = st.selectbox("Marital Status", safe_choices("MaritalStatus"))
has_mortgage = st.selectbox("Has Mortgage", safe_choices("HasMortgage"))
has_dependents = st.selectbox("Has Dependents", safe_choices("HasDependents"))
loan_purpose = st.selectbox("Loan Purpose", safe_choices("LoanPurpose"))
has_cosigner = st.selectbox("Has Co-Signer", safe_choices("HasCoSigner"))

# ---------------- Prepare Input for Model ----------------
user_data = {
    "Age": age,
    "Income": income,
    "LoanAmount": loan_amount,
    "LoanTerm": loan_term,
    "MonthsEmployed": months_employed,
    "Education": education,
    "EmploymentType": employment_type,
    "MaritalStatus": marital_status,
    "HasMortgage": has_mortgage,
    "HasDependents": has_dependents,
    "LoanPurpose": loan_purpose,
    "HasCoSigner": has_cosigner,
}

# Fill technical features using dataset means
technical_defaults = {
    "CreditScore": means.get("CreditScore", 680),
    "InterestRate": means.get("InterestRate", 10.0),
    "DTIRatio": means.get("DTIRatio", 0.35),
    "NumCreditLines": means.get("NumCreditLines", 3),
    "RepaymentRatio": means.get("RepaymentRatio", 0.0)
}

user_data.update({k: v for k, v in technical_defaults.items() if k not in user_data})

# Create DataFrame
input_df = pd.DataFrame([user_data], columns=feature_columns)

# Encode categorical
for col, le in label_encoders.items():
    if col in input_df.columns:
        try:
            input_df[col] = le.transform(input_df[col])
        except:
            input_df[col] = -1  # unseen value handling

# Scale numeric
numeric_cols = input_df.select_dtypes(include=[np.number]).columns
input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])

# ---------------- Prediction ----------------
if st.button("🔍 Predict Loan Default Risk"):
    y_prob = model.predict_proba(input_df)[0][1]
    prediction = 1 if y_prob >= threshold else 0

    st.write("---")
    st.subheader("📊 Prediction Result")
    if prediction == 1:
        st.error(f"⚠️ Applicant is **LIKELY TO DEFAULT** (Probability: {y_prob*100:.2f}%)")
    else:
        st.success(f"✅ Applicant is **LIKELY TO REPAY** (Default Probability: {y_prob*100:.2f}%)")
