from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import os
import pandas as pd

app = FastAPI(title="Fraud Detection API")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, "models", "fraud_model.pkl")

model = joblib.load(model_path)

merchant_risk_map = {
    "electronics": 3,
    "travel": 3,
    "fashion": 2,
    "fuel": 1,
    "grocery": 1
}


class RawTransaction(BaseModel):
    amount: float
    merchant_category: str
    transaction_hour: int
    user_avg_amount: float
    transaction_count: int


@app.get("/")
def home():
    return {"message": "Fraud Detection API Running"}


@app.post("/predict")
def predict(transaction: RawTransaction):
    merchant_risk = merchant_risk_map.get(transaction.merchant_category.lower(), 2)

    is_night = 1 if transaction.transaction_hour < 6 else 0
    is_high_amount = 1 if transaction.amount > 300 else 0
    amount_deviation = transaction.amount - transaction.user_avg_amount

    model_input = pd.DataFrame([{
        "amount": transaction.amount,
        "transaction_hour": transaction.transaction_hour,
        "is_night": is_night,
        "user_avg_amount": transaction.user_avg_amount,
        "amount_deviation": amount_deviation,
        "is_high_amount": is_high_amount,
        "transaction_count": transaction.transaction_count,
        "merchant_risk": merchant_risk
    }])

    prediction = model.predict(model_input)[0]
    probability = model.predict_proba(model_input)[0][1]

    if probability >= 0.75:
        risk_level = "High Risk"
    elif probability >= 0.40:
        risk_level = "Suspicious"
    else:
        risk_level = "Low Risk"

    reasons = []

    if is_high_amount:
        reasons.append("High transaction amount")
    if is_night:
        reasons.append("Unusual night-time transaction")
    if merchant_risk >= 3:
        reasons.append("High-risk merchant category")
    if amount_deviation > 200:
        reasons.append("Transaction amount is much higher than user average")

    return {
        "fraud_prediction": int(prediction),
        "fraud_probability": round(float(probability), 4),
        "risk_level": risk_level,
        "risk_reasons": reasons
    }