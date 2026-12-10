"""Optional SHAP explanations for a fitted sklearn pipeline.

Run only after training on the intended real dataset. SHAP output describes
model associations; it does not establish causal effects.
"""
from pathlib import Path
import pandas as pd

def create_shap_explanations(fitted_pipeline, X_reference, output_dir="artifacts",
                            background_rows=30, explain_rows=40, seed=42):
    try:
        import shap
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Install SHAP with `pip install shap` to generate explanations.") from exc

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    background = X_reference.sample(min(background_rows, len(X_reference)),
                                    random_state=seed)
    sample = X_reference.sample(min(explain_rows, len(X_reference)),
                                random_state=seed + 1)
    # Model-agnostic probability explanations. Small sample limits runtime.
    masker = shap.maskers.Independent(background)
    explainer = shap.Explainer(fitted_pipeline.predict_proba, masker,
                                algorithm="permutation")
    explanation = explainer(sample, max_evals=max(2 * len(X_reference.columns) + 1, 101))
    values = explanation.values
    # For binary classifiers, explain the positive (churn) class.
    if values.ndim == 3:
        values = values[:, :, 1]
    base = explanation.base_values
    if getattr(base, "ndim", 0) == 2:
        base = base[:, 1]
    positive = shap.Explanation(values=values, base_values=base,
                                data=explanation.data, feature_names=list(sample.columns))
    shap.plots.beeswarm(positive, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(out / "shap_summary.png", dpi=160, bbox_inches="tight")
    plt.close()
    importance = pd.DataFrame({"feature": list(sample.columns),
                               "mean_abs_shap": abs(values).mean(axis=0)})
    importance.sort_values("mean_abs_shap", ascending=False).to_csv(
        out / "shap_feature_importance.csv", index=False)
    return importance
