"""
main.py
--------
Runs the full pipeline:
  1. Generate/load data          (Data Engineering)
  2. Exploratory data analysis   (Data Science)
  3. Train + evaluate ML model   (Machine Learning)
  4. AI-generated business report (AI Engineering)
"""

import os

import pandas as pd

from ai_insights import generate_ai_report
from eda import print_eda_report, run_eda
from generate_data import generate_churn_data
from train_model import print_model_report, train_and_evaluate


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # 1. Data
    data_path = "data/customer_churn.csv"
    if not os.path.exists(data_path):
        df = generate_churn_data()
        df.to_csv(data_path, index=False)
    else:
        df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} customer records\n")

    # 2. Data Science: EDA
    eda_summary = run_eda(df)
    print_eda_report(eda_summary)

    # 3. Machine Learning: train + evaluate
    print()
    model_metrics, pipeline = train_and_evaluate(df)
    print_model_report(model_metrics)

    # 4. AI: turn stats into a plain-English report
    print("\n" + "=" * 60)
    print("AI-GENERATED BUSINESS REPORT")
    print("=" * 60)
    report = generate_ai_report(eda_summary, model_metrics)
    print(report)

    with open("outputs/business_report.txt", "w") as f:
        f.write(report)
    print("\nSaved -> outputs/business_report.txt")


if __name__ == "__main__":
    main()