import os
import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)

# Number of records
NUM_RECORDS = 10000

# Categories
merchant_categories = ["grocery", "electronics", "fashion", "fuel", "travel"]
device_types = ["mobile", "web"]
locations = ["CA", "NY", "TX", "FL", "WA"]


def generate_data(n):
    data = []

    for i in range(n):
        user_id = random.randint(1000, 1100)
        amount = round(np.random.exponential(scale=100), 2)

        merchant = random.choice(merchant_categories)
        device = random.choice(device_types)
        location = random.choice(locations)

        transaction_time = datetime.now() - timedelta(
            minutes=random.randint(0, 100000)
        )

        is_fraud = 0

        # Fraud logic
        if amount > 500 and merchant == "electronics":
            is_fraud = 1
        elif amount > 300 and random.random() > 0.7:
            is_fraud = 1
        elif transaction_time.hour < 4 and amount > 200:
            is_fraud = 1

        data.append([
            i,
            user_id,
            amount,
            merchant,
            device,
            location,
            transaction_time,
            is_fraud
        ])

    columns = [
        "transaction_id",
        "user_id",
        "amount",
        "merchant_category",
        "device_type",
        "location",
        "transaction_time",
        "is_fraud"
    ]

    return pd.DataFrame(data, columns=columns)


if __name__ == "__main__":
    df = generate_data(NUM_RECORDS)

    print(df.head())
    print("\nFraud Distribution:\n", df["is_fraud"].value_counts())

    # Save safely inside project data folder
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(BASE_DIR, "data")
    os.makedirs(data_path, exist_ok=True)

    file_path = os.path.join(data_path, "transactions.csv")
    df.to_csv(file_path, index=False)

    print(f"\nDataset saved to {file_path}")