"""
eda.py
------
Data Science layer: exploratory data analysis on the churn dataset.
Produces summary stats that both a human and the AI-insights step will use.
"""

import pandas as pd


def run_eda(df: pd.DataFrame) -> dict:
    summary = {
        "n_customers": len(df),
        "overall_churn_rate": round(df["churned"].mean(), 4),
        "churn_by_contract": df.groupby("contract_type")["churned"]
        .mean()
        .round(4)
        .to_dict(),
        "churn_by_internet_service": df.groupby("internet_service")["churned"]
        .mean()
        .round(4)
        .to_dict(),
        "avg_tenure_churned_vs_retained": df.groupby("churned")["tenure_months"]
        .mean()
        .round(2)
        .to_dict(),
        "avg_support_calls_churned_vs_retained": df.groupby("churned")["support_calls"]
        .mean()
        .round(2)
        .to_dict(),
        "tech_support_effect": df.groupby("has_tech_support")["churned"]
        .mean()
        .round(4)
        .to_dict(),
        "correlation_with_churn": df.select_dtypes("number")
        .corr()["churned"]
        .drop("churned")
        .round(3)
        .sort_values(ascending=False)
        .to_dict(),
    }
    return summary


def print_eda_report(summary: dict) -> None:
    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    print(f"Customers analyzed:      {summary['n_customers']}")
    print(f"Overall churn rate:      {summary['overall_churn_rate']:.1%}")
    print("\nChurn rate by contract type:")
    for k, v in summary["churn_by_contract"].items():
        print(f"  {k:<20} {v:.1%}")
    print("\nChurn rate by internet service:")
    for k, v in summary["churn_by_internet_service"].items():
        print(f"  {k:<20} {v:.1%}")
    print("\nTech support present -> churn rate:")
    for k, v in summary["tech_support_effect"].items():
        label = "Has support" if k == 1 else "No support"
        print(f"  {label:<20} {v:.1%}")
    print("\nFeature correlation with churn:")
    for k, v in summary["correlation_with_churn"].items():
        print(f"  {k:<25} {v:+.3f}")


if __name__ == "__main__":
    df = pd.read_csv("data/customer_churn.csv")
    summary = run_eda(df)
    print_eda_report(summary)
