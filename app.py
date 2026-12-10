
import json
import tempfile
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from data import clean_features, make_synthetic_demo
from features import engineer_features
from modeling import train_and_evaluate

st.set_page_config(page_title="Telecom Churn Risk Model", layout="wide")
st.title("Telecom Churn Risk Model")
st.caption("Customer churn prediction and cost-aware retention analysis")

mode = st.sidebar.radio(
    "Choose workflow",
    ["Predict churn", "Train and evaluate"]
)

if mode == "Predict churn":
    st.subheader("Predict churn using the saved model")
    model_path = Path("artifacts/best_model.joblib")

    if not model_path.exists():
        st.error("Saved model not found. Train a model first.")
    else:
        uploaded = st.file_uploader(
            "Upload customer CSV (Churn column is optional)",
            type=["csv"]
        )

        if uploaded is not None and st.button("Predict churn", type="primary"):
            try:
                bundle = joblib.load(model_path)
                df = pd.read_csv(uploaded)

                # Remove target if present; prediction does not require labels.
                target_names = ["Churn", "churn", "Exited", "left", "Attrition"]
                df = df.drop(
                    columns=[c for c in target_names if c in df.columns],
                    errors="ignore"
                )

                X = engineer_features(clean_features(df))
                expected = bundle["pipeline"].feature_names_in_
                X = X.reindex(columns=expected)

                probabilities = bundle["pipeline"].predict_proba(X)[:, 1]
                threshold = float(bundle["threshold"])

                results = df.copy()
                results["Churn_Probability"] = probabilities.round(4)
                results["Churn_Prediction"] = (
                    probabilities >= threshold
                ).astype(int)
                results["Risk_Level"] = pd.cut(
                    probabilities,
                    bins=[-0.001, threshold, min(1.001, threshold + 0.30), 1.001],
                    labels=["Low", "Medium", "High"],
                    include_lowest=True
                )

                st.success(f"Predictions completed for {len(results)} customers.")
                st.caption(
                    f"Model: {bundle['model_name']} | "
                    f"Decision threshold: {threshold:.2f}"
                )
                st.dataframe(results, use_container_width=True)

                st.download_button(
                    "Download predictions CSV",
                    results.to_csv(index=False),
                    file_name="churn_predictions.csv",
                    mime="text/csv"
                )

                st.warning(
                    "Predictions are estimates from the IBM sample-trained model. "
                    "Validate on your own labelled telecom data before business use."
                )
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

else:
    st.subheader("Train and evaluate a model")
    with st.sidebar:
        uploaded = st.file_uploader(
            "Upload labelled telecom CSV", type=["csv"], key="training_csv"
        )
        demo = st.checkbox(
            "Use synthetic demonstration data",
            value=uploaded is None
        )

    if st.button("Train and evaluate", type="primary"):
        try:
            if uploaded is not None and not demo:
                df = pd.read_csv(uploaded)
                source = "Uploaded dataset"
            elif demo:
                df = make_synthetic_demo(7000)
                source = "Synthetic demonstration dataset"
            else:
                st.error("Upload a labelled CSV or select demo data.")
                st.stop()

            with st.spinner("Training and evaluating models..."):
                with tempfile.TemporaryDirectory() as tmp:
                    metrics, comparison, predictions, _, _ = train_and_evaluate(df, tmp)

            st.session_state["training_result"] = {
                "metrics": metrics,
                "comparison": comparison,
                "predictions": predictions,
                "source": source
            }
            st.success("Training and evaluation completed.")
        except Exception as exc:
            st.error(f"Training failed: {exc}")

    result = st.session_state.get("training_result")
    if result:
        metrics = result["metrics"]
        if result["source"].startswith("Synthetic"):
            st.warning("Demo data: these metrics are not real customer results.")

        st.write("Dataset rows:", metrics["rows"])
        st.write("Selected model:", metrics["best_model"])
        test = metrics["test_metrics"]
        st.write({
            "Accuracy": test["accuracy"],
            "Precision": test["precision"],
            "Recall": test["recall"],
            "ROC-AUC": test["roc_auc"],
            "PR-AUC": test["pr_auc"]
        })
        st.dataframe(result["comparison"], use_container_width=True)
        st.download_button(
            "Download metrics JSON",
            json.dumps(metrics, indent=2),
            file_name="telecom_churn_metrics.json"
        )
