"""
generate_data.py
-----------------
Creates a synthetic telecom customer churn dataset.
In a real project you'd load a CSV from Kaggle (e.g. Telco Customer Churn)
instead of generating one — this generator exists so the whole pipeline
runs end-to-end with no external downloads.
"""

import numpy as np
import pandas as pd

np.random.seed(42)


def generate_churn_data(n_customers: int = 2000) -> pd.DataFrame:
    tenure_months = np.random.randint(1, 72, n_customers)
    monthly_charges = np.round(np.random.normal(65, 25, n_customers).clip(15, 150), 2)
    contract_type = np.random.choice(
        ["Month-to-month", "One year", "Two year"],
        n_customers,
        p=[0.55, 0.25, 0.20],
    )
    support_calls = np.random.poisson(1.5, n_customers)
    has_tech_support = np.random.choice([0, 1], n_customers, p=[0.6, 0.4])
    internet_service = np.random.choice(
        ["DSL", "Fiber optic", "No"], n_customers, p=[0.35, 0.45, 0.20]
    )
    payment_delay_days = np.random.exponential(2, n_customers).clip(0, 30)

    # Build churn probability from a mix of realistic signals (this is what
    # makes the dataset learnable rather than pure noise)
    churn_score = (
        -0.04 * tenure_months
        + 0.015 * monthly_charges
        + 0.35 * support_calls
        + 0.10 * payment_delay_days
        - 1.2 * has_tech_support
        + np.where(contract_type == "Month-to-month", 1.4, 0)
        + np.where(contract_type == "Two year", -1.5, 0)
        + np.where(internet_service == "Fiber optic", 0.5, 0)
    )
    churn_prob = 1 / (1 + np.exp(-(churn_score - churn_score.mean()) / churn_score.std()))
    churn = np.random.binomial(1, churn_prob)

    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:05d}" for i in range(n_customers)],
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "contract_type": contract_type,
            "support_calls": support_calls,
            "has_tech_support": has_tech_support,
            "internet_service": internet_service,
            "payment_delay_days": np.round(payment_delay_days, 1),
            "churned": churn,
        }
    )
    return df


if __name__ == "__main__":
    df = generate_churn_data()
    df.to_csv("data/customer_churn.csv", index=False)
    print(f"Generated {len(df)} rows -> data/customer_churn.csv")
    print(f"Churn rate: {df['churned'].mean():.1%}")
