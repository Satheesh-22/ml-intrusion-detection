"""
Page 6: Live Detection Demo
=============================
Upload a CSV of network traffic and run the detection pipeline.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

st.set_page_config(page_title="Detection Demo", page_icon="🎯", layout="wide")
st.title("Live Detection Demo")

st.markdown("""
Upload a CSV file with network traffic data and run the trained model
to detect attacks. The system will classify each flow and provide
SHAP-based explanations for flagged flows.
""")

# Configuration
col1, col2 = st.columns(2)
with col1:
    model_name = st.selectbox(
        "Model",
        ["random_forest", "xgboost", "svm", "mlp", "autoencoder"]
    )
with col2:
    # Find available trained models
    models_dir = "results/models"
    available_datasets = []
    if os.path.exists(models_dir):
        available_datasets = [d for d in os.listdir(models_dir)
                              if os.path.isdir(os.path.join(models_dir, d))]
    dataset = st.selectbox("Trained on Dataset", available_datasets or ["cicids2017"])

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("Uploaded Data Preview")
    st.dataframe(df.head(20), use_container_width=True)
    st.metric("Total Flows", len(df))

    if st.button("Run Detection"):
        model_dir = os.path.join(models_dir, dataset)

        if not os.path.exists(model_dir):
            st.error(f"No trained model found at {model_dir}. Train models first.")
        else:
            try:
                from src.pipeline.detect import DetectionPipeline

                with st.spinner("Running detection..."):
                    pipeline = DetectionPipeline(model_dir, model_name)
                    results = pipeline.predict(df)

                # Summary metrics
                n_total = len(results)
                n_attacks = (results["prediction"] == 1).sum()
                n_benign = (results["prediction"] == 0).sum()

                st.subheader("Detection Results")
                col1, col2, col3 = st.columns(3)
                col1.metric("Total Flows", n_total)
                col2.metric("Benign", n_benign, delta=f"{n_benign/n_total*100:.1f}%")
                col3.metric("Attacks Detected", n_attacks,
                            delta=f"{n_attacks/n_total*100:.1f}%",
                            delta_color="inverse")

                # Show flagged attacks
                if n_attacks > 0:
                    st.subheader("Detected Attacks")
                    attacks_df = results[results["prediction"] == 1].sort_values(
                        "attack_probability", ascending=False
                    )
                    st.dataframe(attacks_df.head(50), use_container_width=True)

                # Download results
                csv = results.to_csv(index=False)
                st.download_button(
                    "Download Full Results (CSV)",
                    csv, "detection_results.csv", "text/csv"
                )

            except Exception as e:
                st.error(f"Detection failed: {e}")
                st.exception(e)
