"""
ai_insights.py
---------------
AI layer: feeds the EDA summary + model metrics to an LLM and asks it to
write a plain-English business report a non-technical stakeholder could
read. This is the "AI Engineer" piece of the project — the LLM never
sees raw customer data, only aggregated stats, which also keeps things
privacy-safe.

Uses Groq (genuinely free tier, no billing required, no card needed).
Groq's API is OpenAI-compatible, so it uses the standard `openai` package
pointed at Groq's endpoint.

Requires:  pip install openai
           $env:GROQ_API_KEY="gsk_..."   (PowerShell)
           export GROQ_API_KEY=gsk_...   (Mac/Linux)

Get a free key at: https://console.groq.com  (sign up, no card needed)
"""

import json
import os

SYSTEM_PROMPT = """You are a data analyst assistant. You will be given:
1. Exploratory data analysis (EDA) results from a customer churn dataset
2. Machine learning model performance metrics and feature importances

Write a concise business report (under 300 words) for a non-technical
stakeholder. Structure it as:
- Headline finding (1-2 sentences)
- 3-4 key drivers of churn, explained in plain English
- 2-3 concrete, actionable recommendations
Do not use technical jargon like "ROC-AUC" or "feature importance" in the
final report -- translate everything into business language."""


def build_prompt(eda_summary: dict, model_metrics: dict) -> str:
    payload = {
        "eda_summary": eda_summary,
        "model_accuracy": model_metrics["accuracy"],
        "model_roc_auc": model_metrics["roc_auc"],
        "top_churn_drivers": dict(
            list(model_metrics["feature_importance"].items())[:6]
        ),
    }
    return (
        "Here is the analysis data:\n\n"
        f"{json.dumps(payload, indent=2)}\n\n"
        "Please write the business report as instructed."
    )


def generate_ai_report(eda_summary: dict, model_metrics: dict) -> str:
    """Calls Groq (OpenAI-compatible endpoint) to turn stats into a
    business-readable report. Falls back to a template message if no
    API key / SDK is available, so the pipeline still runs end-to-end
    for demo purposes."""
    api_key = os.environ.get("GROQ_API_KEY")

    if not api_key:
        return (
            "[AI report skipped: no GROQ_API_KEY set]\n"
            "Set the GROQ_API_KEY environment variable and re-run "
            "to get a live AI-generated report here."
        )

    try:
        from openai import OpenAI
    except ImportError:
        return "[AI report skipped: run `pip install openai` first]"

    client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
    user_prompt = build_prompt(eda_summary, model_metrics)

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=600,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )

    return response.choices[0].message.content


if __name__ == "__main__":
    import pandas as pd
    from eda import run_eda
    from train_model import train_and_evaluate

    df = pd.read_csv("data/customer_churn.csv")
    eda_summary = run_eda(df)
    model_metrics, _ = train_and_evaluate(df)

    report = generate_ai_report(eda_summary, model_metrics)
    print("=" * 60)
    print("AI-GENERATED BUSINESS REPORT")
    print("=" * 60)
    print(report)
