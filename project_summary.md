# Telecom Churn Risk Model — Project Summary

## 1. Business problem
A fictional Chennai telecom operator wants to identify customers who may discontinue prepaid or postpaid services. Retention teams need a ranked list that helps them direct limited outreach capacity toward customers with higher estimated churn risk.

## 2. Objective
Build and compare binary classification models using customer tenure, billing, contract, payment, and service information. The model should estimate churn probability, support understandable explanations, and apply a cost-aware decision threshold.

## 3. Data and preparation
The intended input is a public telecom churn dataset with roughly 7,000 customer records. The supplied project code expects one customer per row and a binary `Churn` target. It handles blank strings, converts `TotalCharges` to numeric where present, imputes missing numeric and categorical values inside the training pipeline, and excludes direct customer identifiers. The actual dataset file was not provided with this project; therefore no real-data result is claimed.

## 4. Feature engineering
The workflow derives tenure bands, average historical charge, monthly-versus-historical charge difference, high-monthly-charge flag, estimated remaining customer value, new-customer flag, service count, month-to-month contract flag, support-service count, and internet-service indicator when the required source columns exist.

## 5. Models and validation
Three candidates are compared: Logistic Regression, Random Forest, and Gradient Boosting. Stratified five-fold cross-validation is performed on the development partition. The candidate with the highest mean cross-validated ROC-AUC is selected. A separate validation split chooses the decision threshold; the final model is refit on the full development partition and assessed once on the held-out test set.

## 6. Evaluation and business cost
The test report includes precision, recall, F1, ROC-AUC, PR-AUC, and the confusion matrix. The assignment's cost assumption is encoded as five cost units for a missed churner and one cost unit for an unnecessary offer. The threshold minimises this assumed validation cost. This ratio is an assignment assumption and should be replaced by measured business costs before deployment.

## 7. Explainability and retention actions
Feature importance can be used to inspect which fields influence model predictions. SHAP can be added for global and customer-level explanations after validating the chosen estimator and feature transformations. Retention teams can group customers into high-, medium-, and low-risk bands, then review proposed actions such as service troubleshooting, contract review, or tailored offers. These are recommendations for human review, not automatic decisions.

## 8. Limitations
No real customer dataset, trained artifact, or measured test metrics accompanied this project package. Synthetic data is included only to verify the software workflow. Model performance, the ROC-AUC target of 0.84, and lift in the top deciles remain unverified until the actual dataset is uploaded and training is run. Model explanations show associations and do not prove causes.
