# 💰 Loan Default Risk Prediction

A machine learning project to predict whether a loan applicant is likely to **default** or **repay** using **Logistic Regression**. Built with Python, scikit-learn, and Streamlit.

---

## 📂 Project Structure

```
DM CBP/
│
├── reports/                  # Model evaluation visuals and summary reports
├── venv/                     # Virtual environment (ignored in Git)
│
├── Loan_default.csv          # Dataset
├── train_model_v2.py         # Training script with SMOTE + threshold tuning
├── loan_default_app_v3.py    # Streamlit web app (final version)
│
├── loan_model.pkl            # Trained Logistic Regression model
├── scaler.pkl                # StandardScaler used for input normalization
├── label_encoders.pkl        # Encoders for categorical columns
├── feature_columns.pkl       # Column order reference
├── threshold.pkl             # Optimal threshold value
├── means.pkl                 # Mean values for missing numeric fields
├── metrics.json              # Model metrics summary
│
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

---

## 🧠 Objective

Predict whether a loan applicant will default based on demographic and financial information. The model was trained on ~255,000 records and optimized for balanced recall and precision.

---

## ⚙️ Setup Instructions

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/<your-username>/loan-default-risk-prediction.git
cd loan-default-risk-prediction
```

### 2️⃣ Create a Virtual Environment

```bash
python -m venv venv
```

### 3️⃣ Activate the Virtual Environment

Windows (PowerShell):

```powershell
venv\Scripts\Activate.ps1
```

macOS/Linux (bash):

```bash
source venv/bin/activate
```

### 4️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 🚀 Train the Model (optional)

If you want to retrain the model and regenerate the artifacts in the project root and `reports/`:

```bash
python train_model_v2.py
```

This will:

- Balance data using SMOTE
- Train and evaluate the logistic regression model
- Save trained artifacts and reports in `/reports`

### 💻 Run the Web App

Launch the interactive prediction UI:

```bash
streamlit run loan_default_app_v3.py
```

Then open the provided local URL (e.g., http://localhost:8501) in your browser.

---

## 📊 Model Overview

| Metric    | Score |
|-----------|:-----:|
| Accuracy  | 0.811 |
| Precision | 0.304 |
| Recall    | 0.485 |
| F1-Score  | 0.374 |
| ROC-AUC   | 0.759 |

The model uses an optimized threshold (0.64) for better F1 balance.

---

## 🧾 Features Used

- Age, Income, LoanAmount, CreditScore, LoanTerm, DTIRatio
- EmploymentType, MaritalStatus, HasMortgage, HasCoSigner
- Feature engineered: `RepaymentRatio = LoanAmount / (Income + 1)`

---

## 🌐 Streamlit App Features

- Modern UI with color-coded prediction results
- Sidebar showing model metrics and ROC/PR plots
- Real-time prediction of applicant risk probability

---

## 🧩 Tech Stack

- Python – Core programming language
- pandas / numpy – Data handling
- scikit-learn – Machine learning
- imbalanced-learn – SMOTE balancing
- matplotlib / seaborn – Visualization
- Streamlit – Web application framework

---

## 🏁 Result

A trained logistic regression model capable of predicting loan default probability with strong interpretability and balanced performance. The Streamlit app provides a clean, interactive interface for real-time predictions.

