import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from data import make_synthetic_demo
from modeling import train_and_evaluate

st.set_page_config(page_title="Telecom Churn Risk Model", page_icon="📉", layout="wide")
st.title("Telecom Churn Risk Model")
st.caption("Customer churn prediction and cost-aware retention prioritisation")

with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Upload telecom churn CSV", type=["csv"])
    demo = st.checkbox("Use synthetic demonstration data", value=uploaded is None)
    st.caption("Synthetic data is for software testing only; its metrics are not real customer results.")
    run = st.button("Train and evaluate", type="primary", use_container_width=True)

if run:
    try:
        if uploaded is not None and not demo:
            df = pd.read_csv(uploaded)
            source = "Uploaded dataset"
        elif demo:
            df = make_synthetic_demo(7000)
            source = "Synthetic demonstration dataset"
        else:
            st.error("Upload a CSV or select the synthetic demonstration option.")
            st.stop()

        with st.spinner("Cleaning data, comparing models, and evaluating the selected model..."):
            with tempfile.TemporaryDirectory() as tmp:
                metrics, comparison, predictions, _, _ = train_and_evaluate(df, tmp)
                lift_path = Path(tmp) / "lift_chart.png"
                st.session_state["result"] = {
                    "metrics": metrics,
                    "comparison": comparison,
                    "predictions": predictions,
                    "source": source,
                    "lift": lift_path.read_bytes(),
                }
        st.success("Training and held-out evaluation completed.")
    except Exception as exc:
        st.error(f"Could not train model: {exc}")

result = st.session_state.get("result")
if result:
    metrics = result["metrics"]
    if result["source"].startswith("Synthetic"):
        st.warning("DEMO MODE: all metrics below are generated from synthetic data.")
    st.subheader("Dataset overview")
    a, b, c = st.columns(3)
    a.metric("Rows used", f'{metrics["rows"]:,}')
    b.metric("Churn rate", f'{metrics["churn_rate"]:.1%}')
    c.metric("Selected model", metrics["best_model"])

    st.subheader("Held-out test results")
    test = metrics["test_metrics"]
    cols = st.columns(5)
    for col, key in zip(cols, ["precision", "recall", "roc_auc", "pr_auc", "f1"]):
        col.metric(key.replace("_", " ").upper(), f'{test[key]:.3f}')
    st.caption(
        f'Cost-sensitive threshold: {test["threshold"]:.3f} | '
        f'Estimated test cost under 5:1 assumption: {test["estimated_cost"]:.0f}'
    )
    st.dataframe(result["comparison"], use_container_width=True, hide_index=True)
    st.subheader("Lift by risk decile")
    st.image(result["lift"], use_container_width=True)
    st.subheader("Confusion matrix")
    st.write({
        "True negatives": test["tn"], "False positives": test["fp"],
        "False negatives": test["fn"], "True positives": test["tp"],
    })
    st.subheader("Retention segments")
    st.write(
        "High risk: review the highest predicted-risk customers for retention contact. "
        "Medium risk: monitor usage and service issues. Low risk: use routine service "
        "communication. Set cut-offs with the retention team and validate them against "
        "campaign capacity."
    )
    st.info(
        "Model scores are predictive associations, not causal explanations. Review "
        "fairness, privacy, calibration, and drift before operational use."
    )
    st.download_button(
        "Download metrics JSON", json.dumps(metrics, indent=2),
        file_name="telecom_churn_metrics.json", mime="application/json"
    )
    st.download_button(
        "Download held-out predictions CSV", result["predictions"].to_csv(index=False),
        file_name="telecom_churn_test_predictions.csv", mime="text/csv"
    )
else:
    st.info("Upload a CSV or select synthetic demonstration data, then click Train and evaluate.")
    st.markdown("**Supported target column:** `Churn` (Yes/No or 1/0). Common IBM Telco columns are supported.")
