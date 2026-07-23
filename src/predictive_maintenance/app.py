from __future__ import annotations

from pathlib import Path
import os

import pandas as pd
import streamlit as st

from predictive_maintenance.constants import RAW_FEATURES
from predictive_maintenance.drift import compare_to_reference, load_reference_profile
from predictive_maintenance.inference import MaintenancePredictor

st.set_page_config(page_title="Smart Factory ML", page_icon="🏭", layout="wide")
st.title("🏭 Smart Factory Failure Prediction")
st.caption("Portfolio-grade predictive maintenance demo: risk, failure type, SHAP and drift monitoring.")

predictor = MaintenancePredictor(os.getenv("MODEL_DIR", "models"))
if not predictor.ready:
    st.error(
        "No trained model was found. Run `python -m predictive_maintenance.train "
        "--config config/default.yaml` and refresh this page."
    )
    st.stop()

single_tab, batch_tab, drift_tab = st.tabs(["Single machine", "Batch CSV", "Data drift"])

with single_tab:
    left, right = st.columns(2)
    with left:
        machine_type = st.selectbox("Machine type", ["L", "M", "H"])
        air = st.number_input("Air temperature [K]", 250.0, 400.0, 300.0, 0.1)
        process = st.number_input("Process temperature [K]", 250.0, 450.0, 310.0, 0.1)
    with right:
        speed = st.number_input("Rotational speed [rpm]", 0.0, 10000.0, 1500.0, 1.0)
        torque = st.number_input("Torque [Nm]", 0.0, 500.0, 40.0, 0.1)
        wear = st.number_input("Tool wear [min]", 0.0, 10000.0, 100.0, 1.0)
    explain = st.checkbox("Generate SHAP explanation", value=True)
    if st.button("Predict failure risk", type="primary"):
        frame = pd.DataFrame([{
            "Type": machine_type,
            "Air temperature [K]": air,
            "Process temperature [K]": process,
            "Rotational speed [rpm]": speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": wear,
        }])
        try:
            result = predictor.predict(frame, include_explanation=explain)[0]
            st.metric("Failure risk", f"{result['failure_risk']:.1%}")
            st.write(f"**Operational status:** {result['status']}")
            st.write(
                f"**Predicted failure type:** {result['predicted_failure_type']} "
                f"({result['failure_type_confidence']:.1%} confidence)"
            )
            if result.get("top_drivers"):
                st.subheader("Top local drivers")
                st.dataframe(pd.DataFrame(result["top_drivers"]), use_container_width=True)
        except Exception as exc:
            st.exception(exc)

with batch_tab:
    uploaded = st.file_uploader("Upload a CSV with the six required input columns", type="csv")
    if uploaded is not None:
        batch = pd.read_csv(uploaded)
        st.dataframe(batch.head(), use_container_width=True)
        if st.button("Run batch prediction"):
            try:
                predictions = predictor.predict(batch, include_explanation=False)
                output = pd.concat([batch.reset_index(drop=True), pd.DataFrame(predictions)], axis=1)
                st.dataframe(output, use_container_width=True)
                st.download_button(
                    "Download predictions",
                    output.to_csv(index=False).encode("utf-8"),
                    file_name="machine_failure_predictions.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.exception(exc)

with drift_tab:
    st.write("Compare new machine readings with the training reference distribution.")
    drift_upload = st.file_uploader("Upload current production data", type="csv", key="drift")
    profile_path = Path(os.getenv("MODEL_DIR", "models")) / "reference_profile.json"
    if drift_upload is not None and st.button("Check drift"):
        if not profile_path.exists():
            st.error("Reference profile is missing. Retrain the project.")
        else:
            current = pd.read_csv(drift_upload)
            missing = [name for name in RAW_FEATURES if name not in current.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
            else:
                report = compare_to_reference(current, load_reference_profile(profile_path))
                st.metric("Dataset status", report["summary"]["dataset_status"])
                st.dataframe(pd.DataFrame(report["features"]), use_container_width=True)

st.divider()
st.caption("Educational portfolio project. Do not use as the sole basis for safety-critical maintenance decisions.")
