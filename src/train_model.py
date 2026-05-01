import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib

# Load data
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
file_path = os.path.join(BASE_DIR, "data", "processed_transactions.csv")

df = pd.read_csv(file_path)

# -------------------------------
# Select Features (important)
# -------------------------------
features = [
    "amount",
    "transaction_hour",
    "is_night",
    "user_avg_amount",
    "amount_deviation",
    "is_high_amount",
    "transaction_count",
    "merchant_risk"
]

X = df[features]
y = df["is_fraud"]

# -------------------------------
# Train/Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------------
# Model
# -------------------------------
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# -------------------------------
# Predictions
# -------------------------------
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# -------------------------------
# Evaluation
# -------------------------------
print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred))

print("\n=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred))

print("\n=== ROC-AUC Score ===")
print(roc_auc_score(y_test, y_prob))

# -------------------------------
# Save Model
# -------------------------------
model_path = os.path.join(BASE_DIR, "models", "fraud_model.pkl")
os.makedirs(os.path.dirname(model_path), exist_ok=True)

joblib.dump(model, model_path)

print(f"\nModel saved to: {model_path}")