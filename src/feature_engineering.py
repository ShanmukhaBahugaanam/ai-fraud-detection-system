import pandas as pd
import os

# Load dataset
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
file_path = os.path.join(BASE_DIR, "data", "transactions.csv")

df = pd.read_csv(file_path)

# Convert to datetime
df["transaction_time"] = pd.to_datetime(df["transaction_time"])

# -------------------------------
# Feature 1: Transaction Hour
# -------------------------------
df["transaction_hour"] = df["transaction_time"].dt.hour

# -------------------------------
# Feature 2: Night Transaction (high fraud risk)
# -------------------------------
df["is_night"] = df["transaction_hour"].apply(lambda x: 1 if x < 6 else 0)

# -------------------------------
# Feature 3: User Average Amount
# -------------------------------
df["user_avg_amount"] = df.groupby("user_id")["amount"].transform("mean")

# -------------------------------
# Feature 4: Deviation from User Avg
# -------------------------------
df["amount_deviation"] = df["amount"] - df["user_avg_amount"]

# -------------------------------
# Feature 5: High Amount Flag
# -------------------------------
df["is_high_amount"] = df["amount"].apply(lambda x: 1 if x > 300 else 0)

# -------------------------------
# Feature 6: Transaction Frequency (per user)
# -------------------------------
df["transaction_count"] = df.groupby("user_id")["transaction_id"].transform("count")

# -------------------------------
# Feature 7: Merchant Risk Encoding
# -------------------------------
merchant_risk = {
    "electronics": 3,
    "travel": 3,
    "fashion": 2,
    "fuel": 1,
    "grocery": 1
}

df["merchant_risk"] = df["merchant_category"].map(merchant_risk)

# -------------------------------
# Save processed dataset
# -------------------------------
processed_path = os.path.join(BASE_DIR, "data", "processed_transactions.csv")
df.to_csv(processed_path, index=False)

print("Feature Engineering Completed")
print(df.head())
print(f"\nSaved to: {processed_path}")