# Telecom Churn Risk Model

A reproducible machine-learning project for estimating which telecom customers may discontinue service and prioritising retention outreach using an explicit cost-sensitive decision rule.

## What is included
- CSV upload support for the IBM-style Telco Customer Churn schema.
- Data validation, cleaning, and leakage-aware feature engineering.
- Logistic Regression, Random Forest, and Gradient Boosting.
- Stratified 5-fold cross-validation on the training partition.
- Held-out test evaluation: precision, recall, ROC-AUC, PR-AUC, confusion matrix.
- Cost-aware threshold selection from an internal validation split. The configured cost is 5 for a missed churner (false negative) and 1 for an unnecessary retention offer (false positive).
- Lift-by-decile chart, global feature importance, optional SHAP explanation.
- Streamlit dashboard and a reproducible command-line training workflow.

## Important data note
No real customer dataset was supplied with this project. The app can generate a clearly labelled synthetic demonstration dataset, but synthetic results are **not** evidence of performance on real telecom customers. For a valid internship result, upload the actual public dataset used in your work and rerun training. Do not report demo metrics as real-world results.

## Expected dataset
One row per customer and a binary target named `Churn` (values such as Yes/No or 1/0). Common IBM Telco columns are supported, including `tenure`, `MonthlyCharges`, `TotalCharges`, `Contract`, `InternetService`, and service add-ons. The code also accepts a few common alternate target names (`churn`, `Exited`, `left`).

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Upload a CSV in the sidebar, or select the synthetic demonstration data option. To train from a local CSV:
```bash
python train.py --data data/telco_churn.csv --output-dir artifacts
```

Optional SHAP explanations (requires the SHAP dependency):
```bash
python explain.py --data data/telco_churn.csv
```
This creates `artifacts/shap_summary.png` and `artifacts/shap_feature_importance.csv`. The explanation sample is deliberately limited to keep runtime manageable.

Outputs include:
- `artifacts/best_model.joblib`
- `artifacts/metrics.json`
- `artifacts/model_comparison.csv`
- `artifacts/test_predictions.csv`
- `artifacts/lift_chart.png`
- `artifacts/feature_importance.csv`

## GitHub deployment
1. Push this repository to GitHub.
2. In Streamlit Community Cloud, choose **New app**, select this repository, branch `main`, and file `app.py`.
3. Deploy. The app trains in memory when a CSV is uploaded; it does not persist customer data to a hosted database.
4. For repeatable production deployment, train locally or in CI and securely manage the model artifact. Do not commit private customer data or secrets.

## Method
The data is split into a development partition and a held-out test partition using stratification. Candidate models are compared by mean cross-validated ROC-AUC on the development partition. A separate validation split inside development data chooses the threshold that minimises `5 × false negatives + 1 × false positives`. The selected model is then refit on all development data and evaluated once on the untouched test set.

## Limitations
- The 5:1 cost ratio is an assignment assumption, not a measured business cost.
- The threshold is selected using a validation split and may vary with the sample.
- Feature importance and SHAP explanations describe model behaviour, not causality.
- Performance can change with customer mix, time, data quality, and intervention policy.
- A real deployment requires privacy review, drift monitoring, calibration checks, and human review of retention decisions.
