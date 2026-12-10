# Telecom Churn Risk Model

A reproducible machine-learning project for estimating which telecom customers may discontinue service and prioritising retention outreach using a cost-sensitive decision rule.

## Included
- CSV upload support for common IBM Telco-style customer data.
- Target validation, basic cleaning, and feature engineering.
- Logistic Regression, Random Forest, and Gradient Boosting.
- Stratified 5-fold cross-validation on the development partition.
- Held-out evaluation: precision, recall, F1, ROC-AUC, PR-AUC, and confusion matrix.
- Cost-aware threshold selection using a separate validation split.
- Lift-by-decile chart, Streamlit dashboard, and command-line training.
- Optional SHAP explanations after model training.

## Data integrity note
No real customer dataset was supplied with this project. The built-in synthetic dataset is for software demonstration only. Its metrics must not be reported as real-world performance. Use the intended public or authorised dataset and rerun the workflow before making claims about model accuracy.

## Expected dataset
One row per customer and a binary target named `Churn` (Yes/No or 1/0). Common IBM Telco columns are supported, including `tenure`, `MonthlyCharges`, `TotalCharges`, `Contract`, `InternetService`, and service add-ons. Alternate target names `churn`, `Exited`, `left`, and `Attrition` are accepted.

## Install and run
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Train from a CSV:
```bash
python train.py --data data/telco_churn.csv --output-dir artifacts
```

Generate SHAP explanations after training:
```bash
python explainability.py --data data/telco_churn.csv --model artifacts/best_model.joblib
```

## Generated artifacts
- `artifacts/best_model.joblib`
- `artifacts/metrics.json`
- `artifacts/model_comparison.csv`
- `artifacts/test_predictions.csv`
- `artifacts/lift_chart.png`
- `artifacts/shap_summary.png` (optional)
- `artifacts/shap_feature_importance.csv` (optional)

## Evaluation method
The data is split into a development partition and a held-out test partition using stratification. Candidate models are compared by mean cross-validated ROC-AUC on the development partition. A separate validation split within development data selects the threshold that minimises `5 × false negatives + 1 × false positives`. The selected model is refit on the full development partition and evaluated once on the untouched test partition.

## Limitations
- The 5:1 cost ratio is an assignment assumption, not a measured business cost.
- Thresholds depend on the sample and business costs.
- Feature importance and SHAP explanations describe model behaviour, not causality.
- Performance can change with customer mix, time, data quality, and intervention policy.
- Real deployment requires privacy review, drift monitoring, calibration checks, and human review of retention decisions.
