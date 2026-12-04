import pandas as pd

def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific behavioral ratios for churn prediction."""
    data = df.copy()
    data["tickets_per_month"] = data["support_tickets"] / data["tenure_months"].clip(lower=1)
    data["spend_per_ticket"] = data["monthly_spend_inr"] / (data["support_tickets"] + 1)
    data["inactivity_ratio"] = data["last_login_days"] / (data["tenure_months"].clip(lower=1) * 30.0)
    return data
