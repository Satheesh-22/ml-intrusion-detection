"""
Page 3: Model Comparison
========================
Side-by-side comparison across datasets and models.
Includes cross-dataset generalization results.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
import glob

st.set_page_config(page_title="Model Comparison", page_icon="📈", layout="wide")
st.title("Model Comparison")

# Load all available results
results_dir = "results/tables"
figures_dir = "results/figures"

# Aggregate results across datasets
all_results = {}
if os.path.exists(results_dir):
    for f in sorted(os.listdir(results_dir)):
        if f.endswith("_results.csv") and not f.startswith("cross_dataset"):
            name = f.replace("_results.csv", "")
            df = pd.read_csv(os.path.join(results_dir, f), index_col=0)
            all_results[name] = df

if not all_results:
    st.warning("No results found. Run training first.")
    st.stop()

# Comparison across datasets
st.subheader("F1 Score Across Datasets")

comparison_data = []
for exp_name, df in all_results.items():
    for model_name in df.index:
        comparison_data.append({
            "Experiment": exp_name,
            "Model": model_name,
            "F1": df.loc[model_name, "f1"] if "f1" in df.columns else None,
            "ROC-AUC": df.loc[model_name, "roc_auc"] if "roc_auc" in df.columns else None,
        })

if comparison_data:
    comp_df = pd.DataFrame(comparison_data)

    fig = px.bar(
        comp_df, x="Model", y="F1", color="Experiment", barmode="group",
        title="F1 Score by Model and Dataset",
    )
    fig.update_layout(yaxis_range=[0, 1.05])
    st.plotly_chart(fig, use_container_width=True)

# Show confusion matrices if available
st.subheader("Confusion Matrices")
if os.path.exists(figures_dir):
    dataset_dirs = [d for d in sorted(os.listdir(figures_dir))
                    if os.path.isdir(os.path.join(figures_dir, d)) and d != "cross_dataset"]
    col_cm1, col_cm2 = st.columns(2)
    with col_cm1:
        selected_cm_dataset = st.selectbox("Dataset", dataset_dirs, key="cm_ds")
    with col_cm2:
        cm_mode = st.selectbox("Mode", ["Binary", "Multi-class"], key="cm_mode")

    if cm_mode == "Binary":
        dataset_path = os.path.join(figures_dir, selected_cm_dataset)
    else:
        dataset_path = os.path.join(figures_dir, selected_cm_dataset, "multiclass")

    if os.path.isdir(dataset_path):
        cm_files = sorted(glob.glob(os.path.join(dataset_path, "confusion_matrix_*.png")))
        if cm_files:
            cols = st.columns(min(len(cm_files), 3))
            for i, cm_file in enumerate(cm_files):
                with cols[i % 3]:
                    st.image(cm_file, use_container_width=True)
        else:
            st.info(f"No {cm_mode.lower()} confusion matrices found for {selected_cm_dataset}.")
    else:
        st.info(f"No {cm_mode.lower()} results for {selected_cm_dataset}. Run multi-class training first.")

# Show ROC comparison if available
st.subheader("ROC Curves")
if os.path.exists(figures_dir):
    dataset_dirs = [d for d in sorted(os.listdir(figures_dir))
                    if os.path.isdir(os.path.join(figures_dir, d)) and d != "cross_dataset"]
    selected_roc_dataset = st.selectbox("Dataset (ROC)", dataset_dirs, key="roc_ds")
    roc_file = os.path.join(figures_dir, selected_roc_dataset, "roc_comparison.png")
    if os.path.exists(roc_file):
        st.image(roc_file, use_container_width=True)

# ---- Cross-Dataset Generalization ----
st.markdown("---")
st.subheader("Cross-Dataset Generalization")
st.markdown("""
Tests whether models trained on **one dataset** can detect attacks in **another dataset**.
This is a much harder test than within-dataset evaluation and reveals whether the model
learned general attack patterns or just memorized dataset-specific artifacts.
""")

cross_dataset_dir = os.path.join(results_dir, "cross_dataset")
cross_figures_dir = os.path.join(figures_dir, "cross_dataset")

if os.path.exists(cross_dataset_dir):
    # Transfer matrix heatmaps
    transfer_files = sorted(glob.glob(os.path.join(cross_dataset_dir, "transfer_matrix_*.csv")))
    model_names = [os.path.basename(f).replace("transfer_matrix_", "").replace(".csv", "")
                   for f in transfer_files]

    if model_names:
        selected_model = st.selectbox("Model (Transfer Matrix)", model_names)
        csv_path = os.path.join(cross_dataset_dir, f"transfer_matrix_{selected_model}.csv")
        matrix = pd.read_csv(csv_path, index_col=0)

        # Interactive heatmap
        fig = px.imshow(
            matrix.values.astype(float),
            x=matrix.columns.tolist(),
            y=matrix.index.tolist(),
            text_auto=".3f",
            color_continuous_scale="RdYlGn",
            zmin=0, zmax=1,
            labels={"x": "Test Dataset", "y": "Train Dataset", "color": "F1 Score"},
            title=f"Transfer Matrix — {selected_model} (F1 Score)",
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

        # Show the saved matplotlib heatmap too
        heatmap_path = os.path.join(cross_figures_dir, f"transfer_matrix_{selected_model}.png")
        if os.path.exists(heatmap_path):
            with st.expander("Static heatmap (for dissertation)"):
                st.image(heatmap_path, use_container_width=True)

    # Summary plot
    summary_path = os.path.join(cross_figures_dir, "cross_dataset_summary.png")
    if os.path.exists(summary_path):
        st.subheader("Cross-Dataset Summary")
        st.image(summary_path, use_container_width=True)

    # Detailed results table
    detailed_path = os.path.join(cross_dataset_dir, "detailed_results.csv")
    if os.path.exists(detailed_path):
        with st.expander("Detailed Cross-Dataset Results"):
            detailed = pd.read_csv(detailed_path)
            st.dataframe(
                detailed.style.format("{:.4f}", subset=detailed.select_dtypes(include="number").columns),
                use_container_width=True,
            )
else:
    st.info("Cross-dataset results not available. Run `scripts/run_cross_dataset.py` first.")
