import numpy as np
import pandas as pd

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create interpretable features from fields commonly found in telecom churn data."""
    X = df.copy()
    lower_map = {str(c).lower(): c for c in X.columns}
    def col(name):
        return lower_map.get(name.lower())
    tenure_c, monthly_c, total_c = col("tenure"), col("MonthlyCharges"), col("TotalCharges")

    if tenure_c:
        t = pd.to_numeric(X[tenure_c], errors="coerce")
        X["tenure_band"] = pd.cut(t, [-1, 6, 12, 24, 48, 72, np.inf],
                                  labels=["0-6", "7-12", "13-24", "25-48", "49-72", "72+"]).astype("object")
    if monthly_c and total_c:
        m = pd.to_numeric(X[monthly_c], errors="coerce")
        total = pd.to_numeric(X[total_c], errors="coerce")
        X["average_historical_charge"] = total / (pd.to_numeric(X[tenure_c], errors="coerce").replace(0, np.nan) if tenure_c else 1)
        X["monthly_vs_historical"] = m - X["average_historical_charge"]
        X["high_monthly_charge"] = (m >= m.median()).astype(int)
    if tenure_c and monthly_c:
        t = pd.to_numeric(X[tenure_c], errors="coerce")
        m = pd.to_numeric(X[monthly_c], errors="coerce")
        X["estimated_remaining_value"] = (72 - t.clip(0, 72)) * m
        X["new_customer"] = (t <= 6).astype(int)
    service_cols = [c for c in X.columns if c.lower() in {
        "phoneservice","multiplelines","onlinesecurity","onlinebackup",
        "deviceprotection","techsupport","streamingtv","streamingmovies"
    }]
    if service_cols:
        X["service_count"] = sum(X[c].astype(str).str.lower().eq("yes").astype(int) for c in service_cols)
    contract_c = col("Contract")
    if contract_c:
        X["month_to_month_contract"] = X[contract_c].astype(str).str.lower().str.contains("month").astype(int)
    support_cols = [c for c in X.columns if c.lower() in {"onlinesecurity","techsupport"}]
    if support_cols:
        X["has_support_service"] = sum(X[c].astype(str).str.lower().eq("yes").astype(int) for c in support_cols)
    internet_c = col("InternetService")
    if internet_c:
        X["has_internet"] = (~X[internet_c].astype(str).str.lower().eq("no")).astype(int)
    return X.replace([np.inf, -np.inf], np.nan)
