import numpy as np
import pandas as pd

TARGET_CANDIDATES = ["Churn", "churn", "Exited", "left", "Attrition"]

def normalize_target(df: pd.DataFrame):
    df = df.copy()
    target = next((c for c in TARGET_CANDIDATES if c in df.columns), None)
    if target is None:
        raise ValueError("Target column not found. Expected one of: " + ", ".join(TARGET_CANDIDATES))
    y_raw = df.pop(target)
    if y_raw.isna().any():
        raise ValueError("Target column contains missing values. Remove or resolve them before training.")
    if pd.api.types.is_numeric_dtype(y_raw):
        y = y_raw.astype(int)
    else:
        mapping = {"yes": 1, "true": 1, "1": 1, "churn": 1,
                   "no": 0, "false": 0, "0": 0, "stay": 0}
        y = y_raw.astype(str).str.strip().str.lower().map(mapping)
    if y.isna().any() or not set(pd.Series(y).unique()).issubset({0, 1}):
        raise ValueError("Target must be binary (Yes/No or 1/0).")
    if y.nunique() != 2:
        raise ValueError("Both target classes must be present.")
    return df, y.astype(int), target

def clean_features(X: pd.DataFrame):
    X = X.copy()
    X.columns = [str(c).strip() for c in X.columns]
    X = X.loc[:, ~X.columns.duplicated()]
    # Common IBM Telco formatting issue: TotalCharges may contain blank strings.
    if "TotalCharges" in X.columns:
        X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")
    for col in X.select_dtypes(include=["object"]).columns:
        X[col] = X[col].replace(r"^\s*$", np.nan, regex=True)
    # Drop obvious identifier columns: they should not drive churn decisions.
    for col in ["customerID", "CustomerID", "customer_id", "id"]:
        if col in X.columns:
            X = X.drop(columns=col)
    return X

def make_synthetic_demo(n=7000, seed=42):
    """Synthetic data for software demonstration only; not a substitute for real observations."""
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 73, n)
    monthly = np.clip(rng.normal(68, 22, n), 18, 125)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[.56, .24, .20])
    internet = rng.choice(["Fiber optic", "DSL", "No"], n, p=[.48, .36, .16])
    support = rng.choice(["Yes", "No", "No internet service"], n, p=[.30, .54, .16])
    payment = rng.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n)
    paperless = rng.choice(["Yes", "No"], n, p=[.60, .40])
    partner = rng.choice(["Yes", "No"], n)
    dependents = rng.choice(["Yes", "No"], n, p=[.30, .70])
    phone = rng.choice(["Yes", "No"], n, p=[.90, .10])
    multiple = rng.choice(["Yes", "No", "No phone service"], n, p=[.42, .48, .10])
    online_sec = rng.choice(["Yes", "No", "No internet service"], n, p=[.28, .56, .16])
    backup = rng.choice(["Yes", "No", "No internet service"], n, p=[.35, .49, .16])
    device = rng.choice(["Yes", "No", "No internet service"], n, p=[.32, .52, .16])
    tech = rng.choice(["Yes", "No", "No internet service"], n, p=[.30, .54, .16])
    stream_tv = rng.choice(["Yes", "No", "No internet service"], n, p=[.40, .44, .16])
    stream_movies = rng.choice(["Yes", "No", "No internet service"], n, p=[.39, .45, .16])
    total = np.maximum(0, tenure * monthly + rng.normal(0, 80, n))
    logit = (-1.65 + 1.05*(contract=="Month-to-month") - .035*tenure
             + .012*(monthly-65) + .48*(payment=="Electronic check")
             - .55*(support=="Yes") - .35*(partner=="Yes"))
    prob = 1/(1+np.exp(-logit))
    churn = np.where(rng.random(n) < prob, "Yes", "No")
    return pd.DataFrame({
        "customerID": [f"DEMO{i:05d}" for i in range(n)],
        "gender": rng.choice(["Female", "Male"], n),
        "SeniorCitizen": rng.integers(0, 2, n),
        "Partner": partner, "Dependents": dependents, "tenure": tenure,
        "PhoneService": phone, "MultipleLines": multiple, "InternetService": internet,
        "OnlineSecurity": online_sec, "OnlineBackup": backup,
        "DeviceProtection": device, "TechSupport": tech,
        "StreamingTV": stream_tv, "StreamingMovies": stream_movies,
        "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly.round(2),
        "TotalCharges": total.round(2), "Churn": churn
    })
