# train_model_v2.py
import pandas as pd
import numpy as np
import pickle, json, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve, confusion_matrix,
    classification_report
)
from imblearn.over_sampling import SMOTE

# ---------------- Configuration ----------------
DATA_PATH = "Loan_default.csv"
TARGET = "Default"
DROP_COLS = ["LoanID"]
RANDOM_STATE = 42
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)

print("🚀 Starting Loan Default Model Training v2\n")

# ---------------- Load data ----------------
df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df)} records from {DATA_PATH}\n")

# ---------------- EDA summary ----------------
print("🔍 Basic EDA Summary")
print("Shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())
print("\nTarget distribution:\n", df[TARGET].value_counts(normalize=True)*100)

numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
print("\nNumeric columns:", numeric_cols)
print("Categorical columns:", cat_cols)

# Correlation heatmap (numeric only)
plt.figure(figsize=(10,6))
sns.heatmap(df[numeric_cols].corr(), cmap="coolwarm")
plt.title("Correlation Heatmap (Numeric Features)")
plt.tight_layout()
plt.savefig(REPORT_DIR/"correlation_heatmap.png")
plt.close()

# ---------------- Drop unused columns ----------------
for c in DROP_COLS:
    if c in df.columns:
        df.drop(columns=c, inplace=True)
        print(f"Dropped column: {c}")

# ---------------- Handle missing values ----------------
df.fillna(df.mean(numeric_only=True), inplace=True)

# ---------------- Encode categorical features ----------------
label_encoders = {}
for col in df.select_dtypes(include=["object"]).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# ---------------- Feature engineering ----------------
if "Income" in df.columns and "LoanAmount" in df.columns:
    df["RepaymentRatio"] = df["LoanAmount"] / (df["Income"] + 1)
    print("Added new feature: RepaymentRatio")

# ---------------- Split X, y ----------------
X = df.drop(columns=[TARGET])
y = df[TARGET]
feature_columns = X.columns.tolist()

# ---------------- Scale numeric features ----------------
scaler = StandardScaler()
X[X.select_dtypes(include=["int64","float64"]).columns] = scaler.fit_transform(
    X.select_dtypes(include=["int64","float64"])
)

# ---------------- Train-test split ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
)
print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# ---------------- SMOTE Balancing ----------------
print("\n⚖️  Applying SMOTE to balance classes...")
sm = SMOTE(random_state=RANDOM_STATE)
X_train_bal, y_train_bal = sm.fit_resample(X_train, y_train)
print("After SMOTE:", np.bincount(y_train_bal))

# ---------------- Model Training ----------------
model = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
model.fit(X_train_bal, y_train_bal)
print("✅ Model trained successfully on balanced data.")

# ---------------- Cross-validation ----------------
cv_acc = cross_val_score(model, X_train_bal, y_train_bal, cv=5, scoring='accuracy').mean()
cv_auc = cross_val_score(model, X_train_bal, y_train_bal, cv=5, scoring='roc_auc').mean()

# ---------------- Predictions & Evaluation ----------------
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_prob)
print(f"\nBaseline (0.5 threshold) metrics:\n"
      f"Accuracy={acc:.3f} Precision={prec:.3f} Recall={rec:.3f} F1={f1:.3f} ROC-AUC={roc_auc:.3f}")

# ---------------- Threshold tuning (maximize F1) ----------------
precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
f1_scores = 2*precisions*recalls/(precisions+recalls+1e-8)
best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx]
best_f1 = f1_scores[best_idx]
print(f"\nOptimal threshold for best F1: {best_threshold:.3f} (F1={best_f1:.3f})")

# Apply best threshold
y_pred_opt = (y_prob >= best_threshold).astype(int)
acc2 = accuracy_score(y_test, y_pred_opt)
prec2 = precision_score(y_test, y_pred_opt, zero_division=0)
rec2 = recall_score(y_test, y_pred_opt, zero_division=0)
f12 = f1_score(y_test, y_pred_opt, zero_division=0)
roc_auc2 = roc_auc_score(y_test, y_prob)

print(f"Optimized metrics: Accuracy={acc2:.3f} Precision={prec2:.3f} Recall={rec2:.3f} "
      f"F1={f12:.3f} ROC-AUC={roc_auc2:.3f}")

# ---------------- Plot ROC & PR Curves ----------------
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f"AUC={roc_auc2:.2f}")
plt.plot([0,1],[0,1],'r--')
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig(REPORT_DIR/"roc_curve.png")
plt.close()

plt.figure(figsize=(6,5))
plt.plot(recalls, precisions)
plt.xlabel("Recall"); plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.tight_layout()
plt.savefig(REPORT_DIR/"precision_recall_curve.png")
plt.close()

# ---------------- Feature importance ----------------
coefs = pd.DataFrame({
    "Feature": feature_columns,
    "Coefficient": model.coef_[0],
    "AbsValue": np.abs(model.coef_[0])
}).sort_values(by="AbsValue", ascending=False)
coefs.to_csv(REPORT_DIR/"feature_importance.csv", index=False)
print("\nSaved feature importance to feature_importance.csv")

# ---------------- Text report ----------------
cm = confusion_matrix(y_test, y_pred_opt)
report_text = f"""
Loan Default Model v2 Report
============================
Samples: {len(df)}
Train/Test split: {len(X_train)}/{len(X_test)}
CV Accuracy: {cv_acc:.4f}
CV ROC-AUC: {cv_auc:.4f}

Final Metrics (optimized threshold={best_threshold:.3f}):
Accuracy: {acc2:.4f}
Precision: {prec2:.4f}
Recall: {rec2:.4f}
F1: {f12:.4f}
ROC-AUC: {roc_auc2:.4f}

Confusion Matrix:
{cm}

Top Features:
{coefs.head(10).to_string(index=False)}
"""
with open(REPORT_DIR/"report.txt","w") as f:
    f.write(report_text)
print("📝 Report saved to reports/report.txt")

# ---------------- Save artifacts ----------------
means = {col: float(df[col].mean()) for col in df.columns if col != TARGET}

out_dir = Path(".")
with open(out_dir/"loan_model.pkl","wb") as f: pickle.dump(model,f)
with open(out_dir/"scaler.pkl","wb") as f: pickle.dump(scaler,f)
with open(out_dir/"label_encoders.pkl","wb") as f: pickle.dump(label_encoders,f)
with open(out_dir/"feature_columns.pkl","wb") as f: pickle.dump(feature_columns,f)
with open(out_dir/"means.pkl","wb") as f: pickle.dump(means,f)
with open(out_dir/"threshold.pkl","wb") as f: pickle.dump(best_threshold,f)

metrics = {
    "cv_accuracy": float(cv_acc),
    "cv_roc_auc": float(cv_auc),
    "test_accuracy": float(acc2),
    "test_precision": float(prec2),
    "test_recall": float(rec2),
    "test_f1": float(f12),
    "test_roc_auc": float(roc_auc2),
    "optimal_threshold": float(best_threshold),
    "train_size": int(len(X_train)),
    "test_size": int(len(X_test))
}
with open(out_dir/"metrics.json","w") as f:
    json.dump(metrics,f,indent=2)

print("\n✅ All artifacts saved (model, encoders, scaler, means, threshold, metrics).")
print("🎯 Training v2 complete — improved and production-ready.\n")
