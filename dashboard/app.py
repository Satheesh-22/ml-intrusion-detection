"""
Streamlit Dashboard — ML-Based Intrusion Detection System
==========================================================
Main entry point for the multi-page Streamlit dashboard.

Run with: streamlit run dashboard/app.py
"""

import streamlit as st

st.set_page_config(
    page_title="IDS - ML Attack Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("ML-Based Intrusion Detection System")
st.markdown("### Detectarea atacurilor informatice folosind tehnici de Machine Learning")

st.markdown("""
---

This dashboard presents the results of a machine learning-based intrusion detection system
that compares multiple classification algorithms across three public cybersecurity datasets.

**Key Features:**
- **6 ML models** compared: Random Forest, XGBoost, SVM, MLP, Autoencoder, Ensemble
- **3 datasets**: CICIDS2017, UNSW-NB15, NSL-KDD
- **Cross-dataset generalization** testing
- **SHAP explainability** for understanding model decisions
- **Adversarial robustness** testing against evasion attacks
- **Live detection** demo on uploaded CSV data

---

Navigate using the sidebar to explore different aspects of the system.
""")

st.sidebar.success("Select a page above.")

# Quick overview metrics (loaded from saved results if available)
import os
import json
import pandas as pd

results_dir = "results/tables"
if os.path.exists(results_dir):
    st.subheader("Available Results")
    result_files = [f for f in os.listdir(results_dir) if f.endswith("_results.csv")]
    if result_files:
        for rf in sorted(result_files):
            dataset_mode = rf.replace("_results.csv", "")
            st.markdown(f"- {dataset_mode}")
    else:
        st.info("No results found yet. Run the training pipeline first.")
else:
    st.info(
        "No results directory found. Run the training pipeline:\n\n"
        "```bash\npython -m src.pipeline.train --dataset all\n```"
    )
