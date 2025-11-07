import streamlit as st
import pandas as pd
import numpy as np
import pickle, json
from pathlib import Path

# -------------------- Page Config --------------------
st.set_page_config(page_title="Loan Default Risk Predictor", page_icon="💰", layout="wide")

# -------------------- Custom CSS --------------------
st.markdown("""
    <style>
        body {
            background-color: #f7f9fc;
        }
        .main-title {
            font-size: 2.2rem;
            color: #2E86C1;
            font-weight: 700;
            text-align: center;
        }
        .sub-title {
            text-align: center;
            color: #5D6D7E;
            margin-bottom: 20px;
            font-size: 1.1rem;
        }
        .metric-box {
            background: #ffffff;
            padding: 15px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.05);
            margin-bottom: 15px;
        }
        .stButton>button {
            background: linear-gradient(90deg, #0072ff 0%, #00c6ff 100%);
            color: white;
            border: none;
            padding: 0.6rem 1.2rem;
            border-radius: 10px;
            font-weight: 600;
            width: 100%;
            transition: 0.3s;
        }
        .stButton>button:hover {
            background: linear-gradient(90deg, #005fcc 0%, #00aaff 100%);
        }
        .prediction-card {
            background-color: #ffffff;
            border-radius: 15px;
            padding: 20px;
            box-shadow: 0px 4px 15px rgba(0,0,0,0.1);
            text-align: center;
            margin-top: 20px;
        }
        .prob-bar {
            height: 20px;
            border-radius: 10px;
            background: #e6e6e6;
            overflow: hidden;
            margin-top: 10px;
        }
        .bar-inner {
            height: 100%;
            background: linear-gradient(90deg, #00b09b 0%, #96c93d 100%);
        }
        .bar-inner-danger {
            height: 100%;
            background: linear-gradient(90deg, #ff4b1f 0%, #ff9068 100%);
        }
    </style>
""", unsafe_allow_html=True)

# -------------------- Load Saved Artifacts --------------------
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

# -------------------- Header --------------------
st.markdown('<div class="main-title">💰 Loan Default Risk Prediction</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">AI-powered credit risk predictor with tuned logistic regression model</div>', unsafe_allow_html=True)
st.write("---")

# -------------------- Sidebar --------------------
st.sidebar.header("📊 Model Overview")
st.sidebar.markdown("This optimized model was trained using **SMOTE balancing** and **threshold tuning** for better prediction quality.")
st.sidebar.write("### Model Metrics")
col1, col2 = st.sidebar.columns(2)
col1.metric("Accuracy", f"{metrics.get('test_accuracy', 0):.3f}")
col2.metric("Precision", f"{metrics.get('test_precision', 0):.3f}")
col1.metric("Recall", f"{metrics.get('test_recall', 0):.3f}")
col2.metric("F1 Score", f"{metrics.get('test_f1', 0):.3f}")
st.sidebar.metric("ROC-AUC", f"{metrics.get('test_roc_auc', 0):.3f}")
st.sidebar.metric("Optimal Threshold", f"{metrics.get('optimal_threshold', 0):.3f}")

st.sidebar.markdown("### 📈 Model Visuals")
if (p / "reports/roc_curve.png").exists():
    st.sidebar.image("reports/roc_curve.png", caption="ROC Curve")
if (p / "reports/precision_recall_curve.png").exists():
    st.sidebar.image("reports/precision_recall_curve.png", caption="Precision-Recall Curve")

# -------------------- User Inputs --------------------
st.markdown("### 🧾 Applicant Information")

col1, col2, col3 = st.columns(3)
age = col1.number_input("Applicant Age", 18, 100, 30)
income = col2.number_input("Annual Income (₹)", 10000, 2000000, 50000)
loan_amount = col3.number_input("Loan Amount (₹)", 1000, 1000000, 20000)
loan_term = col1.number_input("Loan Term (months)", 6, 360, 24)
months_employed = col2.number_input("Months Employed", 0, 600, 12)

def safe_choices(col):
    le = label_encoders.get(col)
    return list(le.classes_) if le else ["Unknown"]

education = col3.selectbox("Education", safe_choices("Education"))
employment_type = col1.selectbox("Employment Type", safe_choices("EmploymentType"))
marital_status = col2.selectbox("Marital Status", safe_choices("MaritalStatus"))
has_mortgage = col3.selectbox("Has Mortgage", safe_choices("HasMortgage"))
has_dependents = col1.selectbox("Has Dependents", safe_choices("HasDependents"))
loan_purpose = col2.selectbox("Loan Purpose", safe_choices("LoanPurpose"))
has_cosigner = col3.selectbox("Has Co-Signer", safe_choices("HasCoSigner"))

# -------------------- Prepare Data --------------------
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

technical_defaults = {
    "CreditScore": means.get("CreditScore", 680),
    "InterestRate": means.get("InterestRate", 10.0),
    "DTIRatio": means.get("DTIRatio", 0.35),
    "NumCreditLines": means.get("NumCreditLines", 3),
    "RepaymentRatio": means.get("RepaymentRatio", 0.0)
}

user_data.update({k: v for k, v in technical_defaults.items() if k not in user_data})
input_df = pd.DataFrame([user_data], columns=feature_columns)

# Encode categorical
for col, le in label_encoders.items():
    if col in input_df.columns:
        try:
            input_df[col] = le.transform(input_df[col])
        except:
            input_df[col] = -1

# Scale numeric
numeric_cols = input_df.select_dtypes(include=[np.number]).columns
input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])

# -------------------- Prediction --------------------
if st.button("🔍 Predict Loan Default Risk"):
    y_prob = model.predict_proba(input_df)[0][1]
    prediction = 1 if y_prob >= threshold else 0

    st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
    if prediction == 1:
        st.markdown("### ⚠️ High Default Risk Detected")
        st.write(f"Probability of Default: **{y_prob*100:.2f}%**")
        st.markdown(f"""
        <div class="prob-bar"><div class="bar-inner-danger" style="width:{y_prob*100:.2f}%"></div></div>
        """, unsafe_allow_html=True)
        st.caption("⚠️ The applicant is likely to **default**. Manual review recommended.")
    else:
        st.markdown("### ✅ Low Default Risk")
        st.write(f"Probability of Default: **{y_prob*100:.2f}%**")
        st.markdown(f"""
        <div class="prob-bar"><div class="bar-inner" style="width:{y_prob*100:.2f}%"></div></div>
        """, unsafe_allow_html=True)
        st.caption("✅ The applicant is likely to **repay the loan** on time.")
    st.markdown('</div>', unsafe_allow_html=True)
