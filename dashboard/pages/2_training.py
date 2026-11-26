"""
Page 2: Training Results
========================
Shows training metrics, training times, and learning curves.
Supports both Binary (attack/benign) and Multi-class (attack type) modes.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import os
import json

st.set_page_config(page_title="Training Results", page_icon="🏋️", layout="wide")
st.title("Model Training Results")

results_dir = "results/tables"

if not os.path.exists(results_dir):
    st.warning("No results found. Run training first.")
    st.stop()

# --- Mode selector ---
mode = st.radio("Classification Mode", ["Binary", "Multi-class"], horizontal=True)

if mode == "Binary":
    st.markdown("**Binary**: Is this network flow an attack or benign?")
    result_files = [f for f in os.listdir(results_dir) if f.endswith("_binary_results.csv")]
    if not result_files:
        st.warning("No binary results found. Run: `python -m src.pipeline.train --dataset all`")
        st.stop()

    selected_file = st.selectbox("Dataset", sorted(result_files),
                                  format_func=lambda x: x.replace("_binary_results.csv", "").upper())
    df = pd.read_csv(os.path.join(results_dir, selected_file), index_col=0)

else:
    st.markdown("**Multi-class**: What type of attack is this? (DoS, Probe, Brute Force, etc.)")
    # Multi-class results are in subdirectories
    mc_datasets = []
    for d in os.listdir(results_dir):
        mc_path = os.path.join(results_dir, d, "multiclass", "multiclass_results.csv")
        if os.path.exists(mc_path):
            mc_datasets.append(d)

    if not mc_datasets:
        st.warning("No multi-class results found. Run: `python scripts/run_multiclass_figures.py`")
        st.stop()

    selected_dataset = st.selectbox("Dataset", sorted(mc_datasets),
                                     format_func=lambda x: x.upper().replace("_", "-"))
    df = pd.read_csv(os.path.join(results_dir, selected_dataset, "multiclass", "multiclass_results.csv"), index_col=0)

# --- Results table ---
st.subheader("Results Table")
st.dataframe(df.style.highlight_max(axis=0, color="#90EE90"), use_container_width=True)

# --- Bar chart ---
st.subheader("Metrics Comparison")
metrics_cols = [c for c in df.columns if c in ["accuracy", "precision", "recall", "f1", "roc_auc"]]
if metrics_cols:
    fig = px.bar(
        df[metrics_cols].reset_index().melt(id_vars="index"),
        x="index", y="value", color="variable",
        barmode="group",
        labels={"index": "Model", "value": "Score", "variable": "Metric"},
        title=f"Model Performance ({mode})",
    )
    fig.update_layout(yaxis_range=[0, 1.05])
    st.plotly_chart(fig, use_container_width=True)

# --- Training time ---
if "training_time" in df.columns:
    st.subheader("Training Time")
    fig = px.bar(
        df["training_time"].reset_index(),
        x="index", y="training_time",
        labels={"index": "Model", "training_time": "Time (seconds)"},
        title="Training Time Comparison",
    )
    st.plotly_chart(fig, use_container_width=True)

# --- Security metrics (binary only) ---
if mode == "Binary":
    security_cols = [c for c in df.columns if c in ["false_positive_rate", "false_negative_rate", "detection_rate"]]
    if security_cols:
        st.subheader("Security Metrics")
        st.dataframe(df[security_cols].style.format("{:.4f}"), use_container_width=True)
        st.markdown("""
        - **False Positive Rate**: Benign flows incorrectly flagged as attacks (alert fatigue)
        - **False Negative Rate**: Attacks missed by the detector (security risk)
        - **Detection Rate**: Proportion of attacks correctly identified
        """)

# --- Per-class metrics (multi-class only) ---
if mode == "Multi-class":
    st.subheader("Per-Class Metrics (by Attack Type)")
    st.markdown("Shows which attack types are easy or hard to detect for each model.")

    mc_table_dir = os.path.join(results_dir, selected_dataset, "multiclass")
    per_class_files = sorted([f for f in os.listdir(mc_table_dir) if f.startswith("per_class_")])

    if per_class_files:
        selected_model = st.selectbox(
            "Model",
            [f.replace("per_class_", "").replace(".csv", "") for f in per_class_files],
        )
        pc_path = os.path.join(mc_table_dir, f"per_class_{selected_model}.csv")
        pc_df = pd.read_csv(pc_path, index_col=0)
        st.dataframe(pc_df.style.format("{:.4f}"), use_container_width=True)

        # Bar chart of per-class F1
        if "f1-score" in pc_df.columns:
            # Filter out summary rows
            class_rows = pc_df[~pc_df.index.isin(["accuracy", "macro avg", "weighted avg"])]
            fig = px.bar(
                class_rows.reset_index(),
                x="index", y="f1-score",
                title=f"F1 Score per Attack Type — {selected_model}",
                labels={"index": "Attack Type", "f1-score": "F1 Score"},
            )
            fig.update_layout(yaxis_range=[0, 1.05])
            fig.update_xaxes(tickangle=45)
            st.plotly_chart(fig, use_container_width=True)
