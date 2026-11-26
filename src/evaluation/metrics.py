"""
Evaluation Metrics for Intrusion Detection
===========================================
Computes standard classification metrics with a focus on metrics
that matter for security: precision (false alarm rate), recall
(missed attack rate), and F1 (balance of both).

Why not just accuracy?
In network traffic, >95% of flows are typically benign. A model that
always predicts "benign" gets 95%+ accuracy but catches zero attacks.
F1-score and ROC-AUC are the primary metrics for IDS evaluation.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
)
import matplotlib.pyplot as plt
import seaborn as sns
import os
import logging

logger = logging.getLogger(__name__)


def compute_metrics(y_true, y_pred, y_proba=None, average="weighted"):
    """
    Compute all classification metrics.

    Parameters
    ----------
    y_true : array-like
        Ground truth labels
    y_pred : array-like
        Predicted labels
    y_proba : array-like, optional
        Predicted probabilities (for ROC-AUC). Shape: (n_samples,) for binary
        or (n_samples, n_classes) for multi-class.
    average : str
        Averaging strategy for multi-class: 'weighted', 'macro', 'micro'

    Returns
    -------
    dict : Metric name -> value
    """
    n_classes = len(np.unique(y_true))
    is_binary = n_classes == 2

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=average, zero_division=0),
    }

    # ROC-AUC requires probability estimates
    if y_proba is not None:
        try:
            if is_binary:
                # For binary, use probability of the positive class
                proba = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
                metrics["roc_auc"] = roc_auc_score(y_true, proba)
            else:
                metrics["roc_auc"] = roc_auc_score(
                    y_true, y_proba, multi_class="ovr", average=average
                )
        except ValueError as e:
            logger.warning(f"Could not compute ROC-AUC: {e}")
            metrics["roc_auc"] = None

    # Security-specific interpretations
    if is_binary:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        # False Positive Rate: legitimate traffic flagged as attack (annoys analysts)
        metrics["false_positive_rate"] = fp / (fp + tn) if (fp + tn) > 0 else 0
        # False Negative Rate: attacks missed by the detector (dangerous)
        metrics["false_negative_rate"] = fn / (fn + tp) if (fn + tp) > 0 else 0
        # Detection Rate: proportion of attacks correctly identified
        metrics["detection_rate"] = tp / (tp + fn) if (tp + fn) > 0 else 0

    return metrics


def compute_per_class_metrics(y_true, y_pred, label_names=None):
    """
    Compute precision, recall, F1 for each class (attack type).
    Useful for understanding which attack types are easy/hard to detect.

    Returns
    -------
    pd.DataFrame : Per-class metrics
    """
    report = classification_report(
        y_true, y_pred, target_names=label_names, output_dict=True, zero_division=0
    )
    # Convert to DataFrame, drop 'accuracy' row, keep per-class + averages
    df = pd.DataFrame(report).transpose()
    return df


def plot_confusion_matrix(y_true, y_pred, label_names=None, title="Confusion Matrix",
                          save_path=None, figsize=(8, 6)):
    """
    Plot a confusion matrix heatmap.
    Normalized version shows percentages (easier to interpret with imbalanced classes).
    """
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    fig, axes = plt.subplots(1, 2, figsize=(figsize[0] * 2, figsize[1]))

    # Raw counts
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=label_names, yticklabels=label_names)
    axes[0].set_title(f"{title} (Counts)")
    axes[0].set_ylabel("True Label")
    axes[0].set_xlabel("Predicted Label")

    # Normalized (percentages)
    sns.heatmap(cm_normalized, annot=True, fmt=".2%", cmap="Blues", ax=axes[1],
                xticklabels=label_names, yticklabels=label_names)
    axes[1].set_title(f"{title} (Normalized)")
    axes[1].set_ylabel("True Label")
    axes[1].set_xlabel("Predicted Label")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Confusion matrix saved to {save_path}")
    plt.close()
    return fig


def plot_roc_curve(y_true, y_proba, title="ROC Curve", save_path=None):
    """
    Plot ROC curve for binary classification.
    The closer the curve to the top-left corner, the better the detector.
    """
    proba = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
    fpr, tpr, _ = roc_curve(y_true, proba)
    auc = roc_auc_score(y_true, proba)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", label="Random (AUC = 0.5)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Detection Rate)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return fig


def plot_roc_comparison(results_dict, y_true, title="ROC Comparison", save_path=None):
    """
    Plot ROC curves for multiple models on the same axes for comparison.

    Parameters
    ----------
    results_dict : dict
        {model_name: y_proba} where y_proba is probability of positive class
    y_true : array-like
        Ground truth labels
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    for model_name, y_proba in results_dict.items():
        proba = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
        fpr, tpr, _ = roc_curve(y_true, proba)
        auc = roc_auc_score(y_true, proba)
        ax.plot(fpr, tpr, label=f"{model_name} (AUC = {auc:.4f})", linewidth=2)

    ax.plot([0, 1], [0, 1], "k--", label="Random", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Detection Rate)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return fig


def metrics_to_dataframe(all_results):
    """
    Convert results from multiple models into a comparison DataFrame.

    Parameters
    ----------
    all_results : dict
        {model_name: metrics_dict} where metrics_dict is from compute_metrics()

    Returns
    -------
    pd.DataFrame : Models as rows, metrics as columns, sorted by F1
    """
    df = pd.DataFrame(all_results).T
    df = df.sort_values("f1", ascending=False)
    return df
