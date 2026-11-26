"""
Page 5: Adversarial Robustness
===============================
Shows how models perform under adversarial evasion attacks.
"""

import streamlit as st
import os
import glob
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Adversarial Robustness", page_icon="⚔️", layout="wide")
st.title("Adversarial Robustness Testing")

st.markdown("""
Tests whether trained models can be **evaded by adversarial perturbations** —
small, calculated modifications to attack traffic that cause misclassification.

**Attack methods:**
- **FGSM** (Fast Gradient Sign Method): Single-step perturbation in gradient direction
- **PGD** (Projected Gradient Descent): Multi-step iterative attack (stronger)

A robust IDS should maintain high detection rates even under adversarial conditions.
""")

figures_dir = "results/figures"
tables_dir = "results/tables"

# Find datasets with adversarial results
datasets_with_adv = []
if os.path.exists(figures_dir):
    for d in os.listdir(figures_dir):
        adv_dir = os.path.join(figures_dir, d, "adversarial")
        if os.path.isdir(adv_dir):
            datasets_with_adv.append(d)

if not datasets_with_adv:
    st.warning("No adversarial results found. Run adversarial evaluation first.")
    st.stop()

selected_dataset = st.selectbox("Dataset", datasets_with_adv)
adv_fig_dir = os.path.join(figures_dir, selected_dataset, "adversarial")
adv_table_dir = os.path.join(tables_dir, selected_dataset, "adversarial")

# Results table
results_csv = os.path.join(adv_table_dir, "adversarial_results.csv")
if os.path.exists(results_csv):
    st.subheader("Robustness Results")
    df = pd.read_csv(results_csv)
    st.dataframe(df.style.format("{:.4f}", subset=df.select_dtypes(include="number").columns),
                 use_container_width=True)

    # Highlight key insight
    if "fgsm_evasion_rate" in df.columns:
        most_robust = df.loc[df["fgsm_evasion_rate"].idxmin(), "model"]
        most_vulnerable = df.loc[df["fgsm_evasion_rate"].idxmax(), "model"]
        st.info(
            f"**Most robust model (FGSM):** {most_robust} | "
            f"**Most vulnerable:** {most_vulnerable}"
        )

# Comparison plots
comparison_path = os.path.join(adv_fig_dir, "adversarial_comparison.png")
if os.path.exists(comparison_path):
    st.subheader("Detection Rate: Clean vs Adversarial")
    st.image(comparison_path, use_container_width=True)

evasion_path = os.path.join(adv_fig_dir, "evasion_rates.png")
if os.path.exists(evasion_path):
    st.subheader("Evasion Rates by Attack Method")
    st.image(evasion_path, use_container_width=True)

# Security interpretation
st.subheader("Security Implications")
st.markdown("""
**Key questions this analysis answers:**
1. Which model is most resistant to adversarial evasion?
2. How much can an attacker degrade detection by crafting traffic?
3. Are tree-based models (RF, XGBoost) more robust than neural networks?
4. What epsilon (perturbation budget) is needed to evade each model?

**For the dissertation:** The gap between clean and adversarial detection rates
quantifies the real-world security risk of deploying each model.
""")
