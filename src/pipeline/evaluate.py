"""
Evaluation Orchestrator
========================
Generates all evaluation artifacts: confusion matrices, ROC curves,
comparison tables, and per-class reports.

Can be run after training to regenerate figures without retraining.
"""

import os
import sys
import json
import logging
import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.evaluation.metrics import (
    compute_metrics,
    compute_per_class_metrics,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_roc_comparison,
    metrics_to_dataframe,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def generate_all_figures(models, data, dataset_name, config, binary=True):
    """
    Generate all evaluation plots for all models.

    Outputs saved to results/figures/{dataset_name}/:
    - confusion_matrix_{model}.png
    - roc_curve_{model}.png
    - roc_comparison.png
    - per_class_report_{model}.csv
    """
    figures_dir = os.path.join(config["paths"]["figures"], dataset_name)
    tables_dir = os.path.join(config["paths"]["tables"], dataset_name)
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    X_test = data["X_test"]
    y_test = data["y_test"]
    label_encoder = data.get("label_encoder")
    label_names = None
    if label_encoder and hasattr(label_encoder, "classes_"):
        label_names = list(label_encoder.classes_)

    all_probas = {}

    for name, model in models.items():
        logger.info(f"Generating figures for {name}...")

        y_pred = model.predict(X_test)

        # Confusion matrix
        plot_confusion_matrix(
            y_test, y_pred,
            label_names=label_names if not binary else ["Benign", "Attack"],
            title=f"{name} - {dataset_name}",
            save_path=os.path.join(figures_dir, f"confusion_matrix_{name}.png"),
        )

        # ROC curve (binary only, or per-class for multi)
        try:
            y_proba = model.predict_proba(X_test)
            all_probas[name] = y_proba

            if binary:
                plot_roc_curve(
                    y_test, y_proba,
                    title=f"ROC Curve - {name} ({dataset_name})",
                    save_path=os.path.join(figures_dir, f"roc_curve_{name}.png"),
                )
        except Exception as e:
            logger.warning(f"Could not generate ROC for {name}: {e}")

        # Per-class metrics (useful for multi-class)
        if not binary and label_names:
            per_class = compute_per_class_metrics(y_test, y_pred, label_names)
            per_class.to_csv(os.path.join(tables_dir, f"per_class_{name}.csv"))

    # ROC comparison plot (all models on same axes)
    if binary and all_probas:
        plot_roc_comparison(
            all_probas, y_test,
            title=f"ROC Comparison - {dataset_name}",
            save_path=os.path.join(figures_dir, "roc_comparison.png"),
        )

    logger.info(f"All figures saved to {figures_dir}")


def generate_comparison_table(all_metrics, dataset_name, config, binary=True):
    """
    Generate a formatted comparison table and save as CSV + LaTeX.
    LaTeX output can be pasted directly into the dissertation.
    """
    tables_dir = os.path.join(config["paths"]["tables"], dataset_name)
    os.makedirs(tables_dir, exist_ok=True)

    df = metrics_to_dataframe(all_metrics)

    # Select columns to display
    display_cols = ["accuracy", "precision", "recall", "f1"]
    if "roc_auc" in df.columns:
        display_cols.append("roc_auc")
    if "training_time" in df.columns:
        display_cols.append("training_time")

    df_display = df[display_cols].round(4)

    # Save CSV
    mode = "binary" if binary else "multiclass"
    csv_path = os.path.join(tables_dir, f"comparison_{mode}.csv")
    df_display.to_csv(csv_path)

    # Save LaTeX (for the dissertation)
    latex_path = os.path.join(tables_dir, f"comparison_{mode}.tex")
    df_display.to_latex(latex_path, caption=f"Model Comparison - {dataset_name} ({mode})")

    logger.info(f"Comparison table saved to {csv_path} and {latex_path}")
    return df_display
