# Customer Churn Prediction with AI-Generated Insights

A single project that walks through all three layers people mean when they
say "DS/AI":

| Layer | File | What it does |
|---|---|---|
| **Data Science** | `eda.py` | Pandas-based exploratory analysis: churn rates by segment, correlations |
| **Machine Learning** | `train_model.py` | scikit-learn `Pipeline` (preprocessing + RandomForest) trained to predict churn |
| **AI Engineering** | `ai_insights.py` | Sends the EDA + model results (not raw data) to Claude, which writes a plain-English business report |

`main.py` wires all three together into one pipeline.

## Why this structure

Real companies don't just want "a model that gets 92% accuracy" — they want
someone who can take that model's output and turn it into a decision a
non-technical stakeholder can act on. That handoff (stats -> LLM -> business
report) is exactly what modern "AI Engineer" roles are being hired to build,
and it's the part most tutorials skip.

## Setup

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...   # get one at console.anthropic.com
python main.py
```

Without an API key, everything still runs — the EDA and ML steps print
normally, and the AI step just tells you it was skipped instead of erroring.

## What you'll see

1. EDA printout: churn rate by contract type, internet service, tech support,
   and which features correlate with churn
2. Model evaluation: accuracy, ROC-AUC, and feature importances
3. An AI-generated business report saved to `outputs/business_report.txt`

## Extending this for your portfolio

- Swap the synthetic data in `generate_data.py` for a real dataset (e.g. the
  [Kaggle Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn))
- Try a different model (XGBoost, logistic regression) and compare
- Add a simple React frontend that calls a FastAPI backend wrapping this
  pipeline — this is where your existing frontend skills plug straight in
- Log every AI report + model version so you can show model drift over time
  (this is what "AI observability" / MLOps roles care about)

## File structure

```
churn-ai-project/
├── generate_data.py   # synthetic dataset (swap for real CSV later)
├── eda.py              # data science: exploratory analysis
├── train_model.py       # machine learning: training + evaluation
├── ai_insights.py        # AI: Claude turns stats into a report
├── main.py                # runs the full pipeline
├── requirements.txt
└── data/ outputs/          # generated at runtime
```
