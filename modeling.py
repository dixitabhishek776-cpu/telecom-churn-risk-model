import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from .data import clean_features, normalize_target
    from .features import engineer_features
except ImportError:
    from data import clean_features, normalize_target
    from features import engineer_features

COST_FN = 5.0
COST_FP = 1.0


def make_column_selector_numeric(X):
    return X.select_dtypes(include=["number", "bool"]).columns.tolist()


def make_column_selector_categorical(X):
    return X.select_dtypes(exclude=["number", "bool"]).columns.tolist()


def make_pipeline(model):
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return Pipeline([
        ("preprocess", ColumnTransformer([
            ("num", numeric, make_column_selector_numeric),
            ("cat", categorical, make_column_selector_categorical),
        ])),
        ("model", model),
    ])


def candidates(seed=42):
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=350, min_samples_leaf=3,
            class_weight="balanced_subsample", random_state=seed, n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=180, learning_rate=0.04, max_depth=2, random_state=seed,
        ),
    }


def choose_cost_threshold(y_true, probabilities, cost_fn=COST_FN, cost_fp=COST_FP):
    thresholds = np.linspace(0.05, 0.95, 181)
    y = np.asarray(y_true)
    costs = []
    for threshold in thresholds:
        pred = (probabilities >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        costs.append((cost_fn * fn + cost_fp * fp, threshold))
    return float(min(costs, key=lambda item: item[0])[1])


def metrics_at_threshold(y, probabilities, threshold):
    pred = (np.asarray(probabilities) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "pr_auc": float(average_precision_score(y, probabilities)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "estimated_cost": float(COST_FN * fn + COST_FP * fp),
    }


def train_and_evaluate(df, output_dir="artifacts", seed=42):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    X, y, target_name = normalize_target(df)
    X = engineer_features(clean_features(X))
    class_counts = y.value_counts()
    if len(class_counts) != 2 or int(class_counts.min()) < 5:
        raise ValueError("At least 5 rows from each churn class are required for stratified 5-fold CV.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=seed, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    model_map = candidates(seed)
    comparison = []

    for name, estimator in model_map.items():
        scores = cross_validate(
            make_pipeline(estimator), X_train, y_train, cv=cv,
            scoring={
                "roc_auc": "roc_auc", "pr_auc": "average_precision",
                "precision": "precision", "recall": "recall",
            },
            n_jobs=None, return_train_score=False,
        )
        comparison.append({
            "model": name,
            "cv_roc_auc_mean": float(np.mean(scores["test_roc_auc"])),
            "cv_roc_auc_std": float(np.std(scores["test_roc_auc"])),
            "cv_pr_auc_mean": float(np.mean(scores["test_pr_auc"])),
            "cv_precision_mean": float(np.mean(scores["test_precision"])),
            "cv_recall_mean": float(np.mean(scores["test_recall"])),
        })

    comparison_df = pd.DataFrame(comparison).sort_values(
        "cv_roc_auc_mean", ascending=False
    ).reset_index(drop=True)
    best_name = comparison_df.iloc[0]["model"]
    best_estimator = model_map[best_name]

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.20, random_state=seed + 1, stratify=y_train
    )
    threshold_model = make_pipeline(best_estimator)
    threshold_model.fit(X_fit, y_fit)
    threshold = choose_cost_threshold(y_val, threshold_model.predict_proba(X_val)[:, 1])

    final_model = make_pipeline(best_estimator)
    final_model.fit(X_train, y_train)
    test_prob = final_model.predict_proba(X_test)[:, 1]
    test_metrics = metrics_at_threshold(y_test, test_prob, threshold)

    comparison_df.to_csv(out / "model_comparison.csv", index=False)
    predictions = pd.DataFrame({
        "actual_churn": y_test.to_numpy(),
        "churn_probability": test_prob,
        "predicted_churn": (test_prob >= threshold).astype(int),
    })
    predictions.to_csv(out / "test_predictions.csv", index=False)
    joblib.dump({
        "pipeline": final_model, "threshold": threshold,
        "model_name": best_name, "features": list(X.columns),
    }, out / "best_model.joblib")

    payload = {
        "target_column": target_name,
        "rows": int(len(df)),
        "development_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "churn_rate": float(y.mean()),
        "best_model": best_name,
        "cost_false_negative": COST_FN,
        "cost_false_positive": COST_FP,
        "test_metrics": test_metrics,
        "cross_validation": comparison,
    }
    (out / "metrics.json").write_text(json.dumps(payload, indent=2))
    make_lift_chart(y_test, test_prob, out / "lift_chart.png")
    return payload, comparison_df, predictions, final_model, X_test


def make_lift_chart(y_true, probabilities, path):
    data = pd.DataFrame({
        "actual": np.asarray(y_true),
        "score": np.asarray(probabilities),
    }).sort_values("score", ascending=False).reset_index(drop=True)
    data["decile"] = pd.qcut(
        np.arange(len(data)), 10, labels=False, duplicates="drop"
    )
    grouped = data.groupby("decile", observed=True)["actual"].mean()
    baseline = data["actual"].mean()
    lift = grouped / baseline if baseline else grouped * 0

    plt.figure(figsize=(8, 4.5))
    plt.bar([f"D{i}" for i in range(1, len(lift) + 1)], lift.values)
    plt.axhline(1, linestyle="--", linewidth=1)
    plt.ylabel("Lift vs. random targeting")
    plt.xlabel("Customer decile (highest predicted risk first)")
    plt.title("Churn lift by risk decile")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
