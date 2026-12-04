import argparse
import joblib
import pandas as pd
from features import add_engineered_features


def assign_risk_tier(prob: float) -> str:
    if prob >= 0.70:
        return "High Risk"
    if prob >= 0.35:
        return "Medium Risk"
    return "Low Risk"


def score_customers(input_csv: str, model_path: str, output_csv: str) -> None:
    df = pd.read_csv(input_csv)
    featured_df = add_engineered_features(df)
    feature_cols = [c for c in featured_df.columns if c not in ("customer_id", "churned")]

    pipeline = joblib.load(model_path)
    probs = pipeline.predict_proba(featured_df[feature_cols])[:, 1]
    preds = (probs >= 0.5).astype(int)

    result = df.copy()
    result["churn_probability"] = probs.round(4)
    result["predicted_churn"] = preds
    result["risk_tier"] = [assign_risk_tier(p) for p in probs]

    result.to_csv(output_csv, index=False)
    print(f"Saved predictions for {len(result)} customers to {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch Customer Churn Scoring")
    parser.add_argument("--input", required=True, help="Path to input customer CSV")
    parser.add_argument("--model", default="models/churn_pipeline.joblib", help="Path to trained joblib pipeline")
    parser.add_argument("--output", default="predictions.csv", help="Output CSV path")
    args = parser.parse_args()
    score_customers(args.input, args.model, args.output)
