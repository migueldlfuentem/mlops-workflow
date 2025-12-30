"""
Generate synthetic customer data for the churn prediction demo.

Run this script to create the sample parquet file for Feast.
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os


def generate_customer_data(n_samples: int = 1000, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic customer churn dataset.

    Args:
        n_samples: Number of samples to generate.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with customer features and churn labels.
    """
    np.random.seed(seed)

    # Generate customer IDs
    customer_ids = [f"CUST{str(i).zfill(5)}" for i in range(1, n_samples + 1)]

    # Generate timestamps spread over the last year
    base_date = datetime.now() - timedelta(days=365)
    timestamps = [
        base_date + timedelta(days=np.random.randint(0, 365))
        for _ in range(n_samples)
    ]

    # Generate features
    tenure_months = np.random.randint(1, 72, n_samples)
    monthly_charges = np.round(np.random.uniform(20, 120, n_samples), 2)
    total_charges = np.round(monthly_charges * tenure_months * np.random.uniform(0.8, 1.2, n_samples), 2)

    # Contract type: 0=Month-to-month, 1=One year, 2=Two year
    contract_type = np.random.choice([0, 1, 2], n_samples, p=[0.5, 0.3, 0.2])

    # Payment method: 0=Electronic check, 1=Mailed check, 2=Bank transfer, 3=Credit card
    payment_method = np.random.choice([0, 1, 2, 3], n_samples, p=[0.35, 0.25, 0.2, 0.2])

    # Support tickets
    num_support_tickets = np.random.poisson(2, n_samples)

    # Generate churn labels (correlated with features)
    # Higher churn probability for: short tenure, month-to-month contracts,
    # electronic check payments, many support tickets
    churn_prob = (
        0.1  # base probability
        + 0.3 * (tenure_months < 12).astype(float)
        + 0.2 * (contract_type == 0).astype(float)
        + 0.15 * (payment_method == 0).astype(float)
        + 0.05 * (num_support_tickets > 3).astype(float)
        - 0.1 * (tenure_months > 48).astype(float)
    )
    churn_prob = np.clip(churn_prob, 0.05, 0.95)
    churn = (np.random.random(n_samples) < churn_prob).astype(int)

    # Create DataFrame
    df = pd.DataFrame({
        "customer_id": customer_ids,
        "event_timestamp": timestamps,
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "contract_type": contract_type,
        "payment_method": payment_method,
        "num_support_tickets": num_support_tickets,
        "churn": churn,
    })

    return df


def main():
    """Generate and save customer data."""
    # Generate data
    df = generate_customer_data(n_samples=1000)

    # Save to parquet
    output_path = os.path.join(os.path.dirname(__file__), "customers.parquet")
    df.to_parquet(output_path, index=False)

    print(f"Generated {len(df)} customer records")
    print(f"Saved to: {output_path}")
    print(f"\nClass distribution:")
    print(df["churn"].value_counts())
    print(f"\nFeature summary:")
    print(df.describe())


if __name__ == "__main__":
    main()
