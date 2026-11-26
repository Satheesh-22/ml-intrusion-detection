"""
Model Comparison Visualization
===============================
Generates publication-quality comparison plots for the dissertation.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os
import logging

logger = logging.getLogger(__name__)


def plot_metrics_comparison(all_metrics, title="Model Comparison", save_path=None):
    """
    Bar chart comparing all models across key metrics.
    Each metric is a group of bars, one per model.
    """
    df = pd.DataFrame(all_metrics).T
    metrics_to_plot = ["accuracy", "precision", "recall", "f1"]
    metrics_to_plot = [m for m in metrics_to_plot if m in df.columns]

    df_plot = df[metrics_to_plot]

    fig, ax = plt.subplots(figsize=(12, 6))
    df_plot.plot(kind="bar", ax=ax, width=0.8)
    ax.set_title(title, fontsize=14)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return fig


def plot_training_time_comparison(all_metrics, save_path=None):
    """Bar chart of training times per model."""
    times = {
        name: metrics.get("training_time", 0)
        for name, metrics in all_metrics.items()
        if metrics.get("training_time") is not None
    }

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(times.keys(), times.values(), color=sns.color_palette("viridis", len(times)))
    ax.set_ylabel("Training Time (seconds)")
    ax.set_title("Model Training Time Comparison")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")

    for bar, val in zip(bars, times.values()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}s", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return fig


def plot_transfer_matrix_heatmap(transfer_matrix, model_name, save_path=None):
    """
    Heatmap of cross-dataset F1 scores.
    Diagonal = within-dataset (expected high), off-diagonal = transfer (reveals generalization).
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        transfer_matrix.astype(float), annot=True, fmt=".3f",
        cmap="RdYlGn", vmin=0, vmax=1, ax=ax,
        linewidths=0.5, square=True,
    )
    ax.set_title(f"Cross-Dataset Transfer Matrix - {model_name}\n(F1 Score)", fontsize=13)
    ax.set_xlabel("Test Dataset")
    ax.set_ylabel("Train Dataset")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return fig


def plot_cross_dataset_summary(transfer_matrices, save_path=None):
    """
    Grouped bar chart: average cross-dataset F1 per model.
    Shows which model generalizes best across datasets.
    """
    summary = {}
    for model_name, matrix in transfer_matrices.items():
        matrix_float = matrix.astype(float)
        # Within-dataset: diagonal mean
        within = np.mean(np.diag(matrix_float.values))
        # Cross-dataset: off-diagonal mean
        mask = ~np.eye(len(matrix_float), dtype=bool)
        cross = np.mean(matrix_float.values[mask])
        summary[model_name] = {"Within-Dataset F1": within, "Cross-Dataset F1": cross}

    df = pd.DataFrame(summary).T

    fig, ax = plt.subplots(figsize=(10, 6))
    df.plot(kind="bar", ax=ax, width=0.7, color=["#2196F3", "#FF5722"])
    ax.set_title("Generalization: Within-Dataset vs Cross-Dataset Performance", fontsize=13)
    ax.set_ylabel("Average F1 Score")
    ax.set_ylim(0, 1.05)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return fig
