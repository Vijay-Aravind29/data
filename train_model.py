"""
train_model.py
---------------
Machine Learning layer: trains a churn classifier and evaluates it.
Uses a scikit-learn Pipeline so preprocessing + model travel together
(this is the pattern you want in real projects, not just here).
"""

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "support_calls",
    "has_tech_support",
    "payment_delay_days",
]
CATEGORICAL_FEATURES = ["contract_type", "internet_service"]
TARGET = "churned"


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=5,
        random_state=42,
        class_weight="balanced",
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def train_and_evaluate(df: pd.DataFrame) -> dict:
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
    }

    # Feature importances (mapped back to readable names)
    ohe = pipeline.named_steps["preprocess"].named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
    feature_names = NUMERIC_FEATURES + cat_names
    importances = pipeline.named_steps["model"].feature_importances_
    feature_importance = dict(
        sorted(zip(feature_names, importances), key=lambda x: -x[1])
    )
    metrics["feature_importance"] = {
        k: round(float(v), 4) for k, v in feature_importance.items()
    }

    joblib.dump(pipeline, "outputs/churn_model.joblib")
    return metrics, pipeline


def print_model_report(metrics: dict) -> None:
    print("=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)
    print(f"Accuracy: {metrics['accuracy']:.1%}")
    print(f"ROC-AUC:  {metrics['roc_auc']:.4f}")
    print("\nTop feature importances:")
    for feat, imp in list(metrics["feature_importance"].items())[:6]:
        print(f"  {feat:<25} {imp:.3f}")


if __name__ == "__main__":
    df = pd.read_csv("data/customer_churn.csv")
    metrics, pipeline = train_and_evaluate(df)
    print_model_report(metrics)
    print("\nModel saved -> outputs/churn_model.joblib")
