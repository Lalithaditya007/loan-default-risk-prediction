import streamlit as st
import pandas as pd
import numpy as np
import pickle

# --------------------------- Load Saved Objects ---------------------------
with open("loan_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("label_encoders.pkl", "rb") as f:
    label_encoders = pickle.load(f)

# --------------------------- Streamlit Setup ---------------------------
st.set_page_config(page_title="Loan Default Risk Prediction", layout="wide")
st.title("💰 Loan Default Risk Prediction")
st.markdown("Enter applicant details below to predict if they are likely to **default or repay** the loan.")

# --------------------------- User Input Fields ---------------------------
st.subheader("🧾 Applicant Information")

age = st.number_input("Applicant Age", min_value=18, max_value=100, value=30)
income = st.number_input("Annual Income (₹)", min_value=10000, max_value=2000000, value=50000)
loan_amount = st.number_input("Loan Amount (₹)", min_value=1000, max_value=1000000, value=20000)
loan_term = st.number_input("Loan Term (months)", min_value=6, max_value=360, value=24)
months_employed = st.number_input("Months Employed", min_value=0, max_value=600, value=12)

education = st.selectbox("Education", list(label_encoders["Education"].classes_))
employment_type = st.selectbox("Employment Type", list(label_encoders["EmploymentType"].classes_))
marital_status = st.selectbox("Marital Status", list(label_encoders["MaritalStatus"].classes_))
has_mortgage = st.selectbox("Has Mortgage", list(label_encoders["HasMortgage"].classes_))
has_dependents = st.selectbox("Has Dependents", list(label_encoders["HasDependents"].classes_))
loan_purpose = st.selectbox("Loan Purpose", list(label_encoders["LoanPurpose"].classes_))
has_cosigner = st.selectbox("Has Co-Signer", list(label_encoders["HasCoSigner"].classes_))

# --------------------------- Create Input Data ---------------------------
# Columns used in training
all_features = [
    'Age', 'Income', 'LoanAmount', 'CreditScore', 'MonthsEmployed', 'NumCreditLines',
    'InterestRate', 'LoanTerm', 'DTIRatio', 'Education', 'EmploymentType', 'MaritalStatus',
    'HasMortgage', 'HasDependents', 'LoanPurpose', 'HasCoSigner'
]

# Technical columns to fill with average values
avg_values = {
    'CreditScore': 680,
    'InterestRate': 10.5,
    'DTIRatio': 0.35,
    'NumCreditLines': 3
}

# Assemble user-friendly inputs
user_data = {
    'Age': age,
    'Income': income,
    'LoanAmount': loan_amount,
    'LoanTerm': loan_term,
    'MonthsEmployed': months_employed,
    'Education': education,
    'EmploymentType': employment_type,
    'MaritalStatus': marital_status,
    'HasMortgage': has_mortgage,
    'HasDependents': has_dependents,
    'LoanPurpose': loan_purpose,
    'HasCoSigner': has_cosigner,
    'CreditScore': avg_values['CreditScore'],
    'InterestRate': avg_values['InterestRate'],
    'DTIRatio': avg_values['DTIRatio'],
    'NumCreditLines': avg_values['NumCreditLines']
}

input_df = pd.DataFrame([user_data])

# --------------------------- Apply Encoding and Scaling ---------------------------
for col, le in label_encoders.items():
    if col in input_df.columns:
        input_df[col] = le.transform(input_df[col])

# Match training feature order
input_df = input_df[all_features]

# Apply scaling
numeric_cols = input_df.select_dtypes(include=[np.number]).columns
input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])

# --------------------------- Predict ---------------------------
if st.button("🔍 Predict Loan Default Risk"):
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.write("---")
    st.subheader("📊 Prediction Result")
    if prediction == 1:
        st.error(f"⚠️ The applicant is **LIKELY TO DEFAULT** (Risk: {probability*100:.2f}%)")
    else:
        st.success(f"✅ The applicant is **LIKELY TO REPAY** (Confidence: {(1 - probability)*100:.2f}%)")

