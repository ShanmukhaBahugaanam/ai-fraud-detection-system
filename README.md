# AI Fraud Detection System for Digital Payments

## Overview
AI-powered fraud detection system that analyzes digital payment transactions and predicts fraud risk using machine learning and a FastAPI prediction API.

## Tech Stack
Python, Pandas, Scikit-learn, Random Forest, FastAPI, Uvicorn, Joblib

## Features
- Synthetic digital payment transaction dataset
- Fraud behavior simulation
- Feature engineering for transaction risk signals
- Random Forest fraud detection model
- Smart API that accepts raw transaction input
- Fraud probability, risk level, and risk reasons

## Project Workflow
1. Generate transaction dataset
2. Engineer fraud-risk features
3. Train Random Forest model
4. Save trained model
5. Serve predictions through FastAPI
6. Test API using Swagger UI

## API Test Example

Input:
{
  "amount": 600,
  "merchant_category": "electronics",
  "transaction_hour": 2,
  "user_avg_amount": 100,
  "transaction_count": 5
}

Output:
{
  "fraud_prediction": 1,
  "fraud_probability": 0.86,
  "risk_level": "High Risk",
  "risk_reasons": [
    "High transaction amount",
    "Unusual night-time transaction",
    "High-risk merchant category",
    "Transaction amount is much higher than user average"
  ]
}

## How to Run

pip install -r requirements.txt

python src/data_preprocessing.py

python src/feature_engineering.py

python src/train_model.py

python -m uvicorn api.app:app --reload

Open:
http://127.0.0.1:8000/docs

## Model Evaluation
The model was evaluated using precision, recall, F1-score, confusion matrix, and ROC-AUC. Since fraud data is imbalanced, recall and ROC-AUC are more useful than accuracy alone.

## Important Note
This project uses synthetic data, so model performance may be higher than real-world performance. In production, real transaction data, stronger validation, monitoring, and drift detection would be required.