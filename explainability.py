"""Optional SHAP explanations for a trained sklearn pipeline.

SHAP values describe model associations; they do not establish causal effects.
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

try:
    from .data import clean_features, normalize_target
    from .features import engineer_features
except ImportError:
    from data import clean_features, normalize_target
    from features import engineer_features


def create_shap_explanations(
    fitted_pipeline, X_reference, output_dir="artifacts",
    background_rows=30, explain_rows=40, seed=42,
):
    try:
        import shap
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Install SHAP with `pip install shap` to generate explanations.") from exc

    if len(X_reference) < 2:
        raise ValueError("At least two rows are required for SHAP explanations.")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    background = X_reference.sample(min(background_rows, len(X_reference)), random_state=seed)
    sample = X_reference.sample(min(explain_rows, len(X_reference)), random_state=seed + 1)

    masker = shap.maskers.Independent(background)
    explainer = shap.Explainer(
        fitted_pipeline.predict_proba, masker, algorithm="permutation"
    )
    explanation = explainer(
        sample, max_evals=max(2 * len(X_reference.columns) + 1, 101)
    )
    values = explanation.values
    if values.ndim == 3:
        values = values[:, :, 1]
    base = explanation.base_values
    if getattr(base, "ndim", 0) == 2:
        base = base[:, 1]

    positive = shap.Explanation(
        values=values, base_values=base, data=explanation.data,
        feature_names=list(sample.columns),
    )
    shap.plots.beeswarm(positive, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(out / "shap_summary.png", dpi=160, bbox_inches="tight")
    plt.close()

    importance = pd.DataFrame({
        "feature": list(sample.columns),
        "mean_abs_shap": abs(values).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    importance.to_csv(out / "shap_feature_importance.csv", index=False)
    return importance


def main():
    parser = argparse.ArgumentParser(description="Create SHAP explanations from a trained model.")
    parser.add_argument("--data", required=True, help="Same CSV schema used for training.")
    parser.add_argument("--model", default="artifacts/best_model.joblib")
    parser.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    df = pd.read_csv(args.data)
    X, _, _ = normalize_target(df)
    X = engineer_features(clean_features(X))
    importance = create_shap_explanations(bundle["pipeline"], X, args.output_dir)
    print(importance.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
