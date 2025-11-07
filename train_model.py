# train_model.py
import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix

# ---------------- Config ----------------
DATA_PATH = "Loan_default.csv"   # Put your CSV here
TARGET = "Default"
DROP_COLS = ["LoanID"]          # Columns to drop
RANDOM_STATE = 42

# ---------------- Load ----------------
df = pd.read_csv(DATA_PATH)
print("Loaded dataset:", DATA_PATH)
print("Shape:", df.shape)

# ---------------- Quick EDA prints ----------------
print("\n--- Missing values (top 20) ---")
print(df.isnull().sum().sort_values(ascending=False).head(20))

print("\n--- Target distribution (%) ---")
print(df[TARGET].value_counts(normalize=True) * 100)

print("\n--- Numeric summary ---")
print(df.describe())

# ---------------- Drop unneeded cols ----------------
for c in DROP_COLS:
    if c in df.columns:
        df = df.drop(columns=[c])
        print(f"Dropped column: {c}")

# ---------------- Feature engineering ----------------
# Add a simple feature: RepaymentRatio = LoanAmount / (Income + 1)
if "Income" in df.columns and "LoanAmount" in df.columns:
    df["RepaymentRatio"] = df["LoanAmount"] / (df["Income"] + 1)
    print("Added feature: RepaymentRatio")

# Optionally transform skewed numeric columns (log) - safe check
num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
num_cols = [c for c in num_cols if c != TARGET]
print("\nNumeric columns used:", num_cols)

# ---------------- Encode categorical columns ----------------
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
print("\nCategorical columns:", cat_cols)

label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = df[col].astype(str)  # safety
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le
    print(f"Encoded {col} -> classes: {list(le.classes_)[:10]}{'...' if len(le.classes_)>10 else ''}")

# ---------------- Prepare X, y ----------------
X = df.drop(columns=[TARGET])
y = df[TARGET]

# Save feature order (important)
feature_columns = X.columns.tolist()
print("\nFinal feature columns (order saved):", feature_columns)

# ---------------- Scale numeric features ----------------
numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
scaler = StandardScaler()
X[numeric_cols] = scaler.fit_transform(X[numeric_cols])
print("\nApplied StandardScaler to numeric columns.")

# ---------------- Train-test split ----------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y)
print(f"\nTrain shape: {X_train.shape}, Test shape: {X_test.shape}")

# ---------------- Model training ----------------
# Use class_weight='balanced' to help with imbalanced target; tune C later if needed
model = LogisticRegression(max_iter=2000, class_weight='balanced', random_state=RANDOM_STATE)
model.fit(X_train, y_train)
print("\nModel training completed.")

# ---------------- Cross-validation ----------------
cv_acc = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy').mean()
cv_auc = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc').mean()
print(f"\n5-fold CV Accuracy: {cv_acc:.4f}")
print(f"5-fold CV ROC-AUC: {cv_auc:.4f}")

# ---------------- Evaluate on test set ----------------
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_prob)

print("\n--- Test set metrics ---")
print(f"Accuracy: {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall: {rec:.4f}")
print(f"F1-score: {f1:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")

print("\nClassification report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred))

# ---------------- Save artifacts ----------------
out_dir = Path(".")
with open(out_dir / "loan_model.pkl", "wb") as f:
    pickle.dump(model, f)
with open(out_dir / "scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open(out_dir / "label_encoders.pkl", "wb") as f:
    pickle.dump(label_encoders, f)
with open(out_dir / "feature_columns.pkl", "wb") as f:
    pickle.dump(feature_columns, f)

# Save means for technical fields so the app can use dataset means
means = {}
# pick a few "technical" columns if they exist
technical_cols = ["CreditScore", "InterestRate", "DTIRatio", "NumCreditLines"]
for c in technical_cols:
    if c in df.columns:
        means[c] = float(df[c].mean())
# also include the mean for new derived columns
for c in ["RepaymentRatio"]:
    if c in df.columns:
        means[c] = float(df[c].mean())

with open(out_dir / "means.pkl", "wb") as f:
    pickle.dump(means, f)

metrics = {
    "cv_accuracy": float(cv_acc),
    "cv_roc_auc": float(cv_auc),
    "test_accuracy": float(acc),
    "test_precision": float(prec),
    "test_recall": float(rec),
    "test_f1": float(f1),
    "test_roc_auc": float(roc_auc),
    "n_train": int(X_train.shape[0]),
    "n_test": int(X_test.shape[0]),
    "feature_count": len(feature_columns)
}

with open(out_dir / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\nSaved artifacts: loan_model.pkl, scaler.pkl, label_encoders.pkl, feature_columns.pkl, means.pkl, metrics.json")
print("✅ Training pipeline finished.")
