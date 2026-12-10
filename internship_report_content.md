# Practical Project: Telecom Churn Risk Model

## Project overview
The hands-on assignment provided by YuvaIntern was titled **Telecom Churn Risk Model**. It described a fictional Chennai telecom operator seeking to identify prepaid and postpaid customers at risk of leaving. The assignment specified a public dataset of approximately 7,000 customers and asked for a cost-aware churn model that a retention team could act upon.

## Problem statement
Customer churn can reduce recurring revenue and increase the cost of acquiring replacement customers. A retention team has limited time and cannot contact every customer with the same priority. A binary classification model can estimate churn probability and help rank customers for further review. The output should support decisions while keeping the final retention action under human control.

## Objectives
1. Clean and validate customer-level telecom data.
2. Build a consistent preprocessing pipeline for numeric and categorical fields.
3. Engineer at least eight useful features where source fields permit.
4. Train Logistic Regression, Random Forest, and Gradient Boosting classifiers.
5. Compare models using stratified five-fold cross-validation.
6. Evaluate the selected model using precision, recall, ROC-AUC, and PR-AUC.
7. Select a decision threshold using the assignment's asymmetric cost assumption.
8. Explain model behaviour and propose retention segments.

## Methodology
The workflow starts by loading a CSV file and validating the binary churn target. Identifier fields are removed from model inputs. Blank values are converted to missing values, and `TotalCharges` is converted to numeric when present. Preprocessing is placed inside a scikit-learn pipeline so that imputation, scaling, and one-hot encoding are fitted only on the training folds. This reduces the risk of data leakage.

Feature engineering derives tenure bands, charge ratios and differences, service counts, contract indicators, new-customer indicators, and support-service indicators when the required columns are present. The data is split into development and held-out test partitions using stratification. Candidate classifiers are compared on the development partition using five-fold cross-validation. A separate validation split selects the probability threshold that minimises five cost units for each missed churner and one cost unit for each unnecessary offer. The selected pipeline is refitted on all development data and evaluated once on the held-out test partition.

## Evaluation plan
The evaluation includes precision, recall, F1-score, ROC-AUC, PR-AUC, and confusion-matrix counts. A lift chart ranks customers by predicted churn risk and compares churn concentration across deciles with random targeting. The assignment specified an ROC-AUC target of at least 0.84 and a clear lift in the top two deciles. These are target criteria, not achieved results unless confirmed by a run on the actual dataset.

## Explainability and retention planning
Feature importance and, where supported, SHAP explanations can help analysts understand the model's strongest predictive signals. High-risk customers may be prioritised for a reviewed retention contact; medium-risk customers may receive service-quality monitoring; low-risk customers may receive routine communications. The model does not establish why a customer leaves, and these segments should be checked for fairness and business suitability before use.

## Project status and evidence
This repository contains an executable implementation and a synthetic-data mode for software demonstration. The actual public telecom dataset and evidence of a completed run were not supplied when this package was prepared. Therefore, no real-world accuracy, ROC-AUC, precision, recall, or lift result is claimed. These fields should be populated from `artifacts/metrics.json` after running the workflow on the actual dataset.

## Conclusion
The project provides a reproducible pipeline for telecom churn risk modelling, cost-aware threshold selection, model comparison, and retention prioritisation. Its validity depends on testing with the intended real dataset, reviewing data quality, and confirming performance on a held-out sample. Before operational use, the operator should also assess calibration, fairness, privacy, drift, and the effectiveness of retention interventions.
