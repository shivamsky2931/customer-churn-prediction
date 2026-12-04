import argparse
import json
import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import add_engineered_features

NUM_FEATURES = [
    "tenure_months",
    "support_tickets",
    "monthly_spend_inr",
    "last_login_days",
    "tickets_per_month",
    "spend_per_ticket",
    "inactivity_ratio",
]
CAT_FEATURES = ["plan_type"]


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CAT_FEATURES),
        ]
    )


def evaluate_and_train(data_path: str, model_out: str, metrics_out: str) -> None:
    df = pd.read_csv(data_path)
    df = add_engineered_features(df)

    X = df.drop(columns=["customer_id", "churned"])
    y = df["churned"]

    candidates = {
        "logistic_regression": LogisticRegression(random_state=42),
        "decision_tree": DecisionTreeClassifier(max_depth=2, random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=50, max_depth=3, random_state=42),
    }

    loo = LeaveOneOut()
    metrics = {}

    for name, clf in candidates.items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("classifier", clf)])
        y_pred = cross_val_predict(pipe, X, y, cv=loo)
        y_prob = cross_val_predict(pipe, X, y, cv=loo, method="predict_proba")[:, 1]

        metrics[name] = {
            "loocv_accuracy": round(float(accuracy_score(y, y_pred)), 4),
            "precision": round(float(precision_score(y, y_pred)), 4),
            "recall": round(float(recall_score(y, y_pred)), 4),
            "f1_score": round(float(f1_score(y, y_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y, y_prob)), 4),
        }

    # Fit final pipeline (Logistic Regression chosen for calibrated probabilities & generalization on small n)
    final_pipeline = Pipeline(
        [("preprocessor", build_preprocessor()), ("classifier", LogisticRegression(random_state=42))]
    )
    final_pipeline.fit(X, y)

    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    joblib.dump(final_pipeline, model_out)

    os.makedirs(os.path.dirname(metrics_out), exist_ok=True)
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Training complete. LOOCV Metrics:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Customer Churn Prediction Pipeline")
    parser.add_argument("--data", default="data/customer-churn-training.csv", help="Path to training CSV")
    parser.add_argument("--model-out", default="models/churn_pipeline.joblib", help="Output path for trained model")
    parser.add_argument("--metrics-out", default="models/metrics.json", help="Output path for evaluation metrics")
    args = parser.parse_args()
    evaluate_and_train(args.data, args.model_out, args.metrics_out)
