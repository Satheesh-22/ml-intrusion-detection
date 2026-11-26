"""
Page 4: Explainability (SHAP)
==============================
Visualizes SHAP analysis results.
"""

import streamlit as st
import os
import glob
import pandas as pd

st.set_page_config(page_title="Explainability", page_icon="🔍", layout="wide")
st.title("Model Explainability (SHAP)")

st.markdown("""
SHAP (SHapley Additive exPlanations) reveals **which network features drive each
model's predictions**. This is critical for security analysts who need to understand
and trust the detector's decisions.

- **Positive SHAP value** → pushes prediction toward "Attack"
- **Negative SHAP value** → pushes prediction toward "Benign"
""")

figures_dir = "results/figures"
tables_dir = "results/tables"

# Find datasets with SHAP results
datasets_with_shap = []
if os.path.exists(figures_dir):
    for d in os.listdir(figures_dir):
        shap_dir = os.path.join(figures_dir, d, "shap")
        if os.path.isdir(shap_dir):
            datasets_with_shap.append(d)

if not datasets_with_shap:
    st.warning("No SHAP results found. Run SHAP analysis first.")
    st.stop()

selected_dataset = st.selectbox("Dataset", datasets_with_shap)
shap_fig_dir = os.path.join(figures_dir, selected_dataset, "shap")
shap_table_dir = os.path.join(tables_dir, selected_dataset, "shap")

# Summary plots
st.subheader("Feature Importance (SHAP Summary)")
summary_plots = sorted(glob.glob(os.path.join(shap_fig_dir, "summary_*.png")))
if summary_plots:
    selected_model = st.selectbox(
        "Model",
        [os.path.basename(f).replace("summary_", "").replace(".png", "") for f in summary_plots]
    )
    summary_path = os.path.join(shap_fig_dir, f"summary_{selected_model}.png")
    if os.path.exists(summary_path):
        st.image(summary_path, use_container_width=True)

# Bar plots
st.subheader("Top Features (Mean |SHAP|)")
bar_plots = sorted(glob.glob(os.path.join(shap_fig_dir, "bar_*.png")))
if bar_plots:
    cols = st.columns(min(len(bar_plots), 2))
    for i, bp in enumerate(bar_plots):
        with cols[i % 2]:
            model_name = os.path.basename(bp).replace("bar_", "").replace(".png", "")
            st.markdown(f"**{model_name}**")
            st.image(bp, use_container_width=True)

# Comparison heatmap
comparison_path = os.path.join(shap_fig_dir, "importance_comparison_heatmap.png")
if os.path.exists(comparison_path):
    st.subheader("Feature Importance Comparison Across Models")
    st.image(comparison_path, use_container_width=True)

# Top features table
if os.path.exists(shap_table_dir):
    st.subheader("Top Features Table")
    table_files = sorted(glob.glob(os.path.join(shap_table_dir, "top_features_*.csv")))
    for tf in table_files:
        model_name = os.path.basename(tf).replace("top_features_", "").replace(".csv", "")
        with st.expander(f"{model_name} — Top Features"):
            df = pd.read_csv(tf)
            st.dataframe(df, use_container_width=True)
