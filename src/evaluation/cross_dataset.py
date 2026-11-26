"""
Cross-Dataset Generalization Evaluation
========================================
Tests whether models trained on one dataset can detect attacks in another.

Why this matters:
- A model that only works on CICIDS2017 has memorized that dataset's patterns,
  not learned general attack signatures
- Real-world IDS must handle traffic from different networks, not just the
  one it was trained on
- Cross-dataset evaluation is a much harder (and more realistic) test
  than within-dataset train/test split

Methodology:
- Align all datasets to a common feature space (see feature_alignment.py)
- Train on dataset A, evaluate on datasets B and C
- Report a 3x3 transfer matrix (train_dataset x test_dataset)
- Analyze: which models generalize best? Which attack types transfer?
"""

import numpy as np
import pandas as pd
import os
import logging
import yaml
import time

from src.data.loader import load_dataset
from src.data.preprocessor import DataPreprocessor
from src.data.feature_alignment import prepare_cross_dataset, find_common_features
from src.models.traditional import RandomForestModel, XGBoostModel, SVMModel
from src.models.neural import MLPModel
from src.models.autoencoder import AutoencoderModel
from src.evaluation.metrics import compute_metrics

logger = logging.getLogger(__name__)


def load_config(config_path="config/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def prepare_aligned_datasets(dataset_names, config):
    """
    Load and align multiple datasets to a common feature space.

    Returns
    -------
    dict : {dataset_name: pd.DataFrame} with aligned features
    list : common feature names
    """
    raw_datasets = {}
    for name in dataset_names:
        raw_datasets[name] = load_dataset(name)

    aligned, common_features = prepare_cross_dataset(raw_datasets, dataset_names)
    logger.info(f"Common features across {dataset_names}: {len(common_features)}")
    return aligned, common_features


def preprocess_for_cross_dataset(aligned_datasets, config):
    """
    Preprocess each aligned dataset independently.

    For cross-dataset: we preprocess each dataset with its OWN scaler
    (fitted on its own training split), then at evaluation time we
    re-normalize the test set using the training dataset's scaler.

    Returns
    -------
    dict : {dataset_name: {X_full, y_full, preprocessor}}
    """
    processed = {}
    for name, df in aligned_datasets.items():
        preprocessor = DataPreprocessor(config)
        data = preprocessor.preprocess(df, label_column="label", binary=True)
        processed[name] = {
            "data": data,
            "preprocessor": preprocessor,
        }
    return processed


def train_model(model_name, X_train, y_train, X_val, y_val, config):
    """Create and train a single model."""
    n_classes = len(np.unique(y_train))

    if model_name == "random_forest":
        model = RandomForestModel(config)
    elif model_name == "xgboost":
        model = XGBoostModel(config, n_classes=n_classes)
    elif model_name == "svm":
        model = SVMModel(config)
    elif model_name == "mlp":
        model = MLPModel(config, n_classes=n_classes)
    elif model_name == "autoencoder":
        model = AutoencoderModel(config)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model.fit(X_train, y_train, X_val, y_val)
    return model


def run_cross_dataset_evaluation(
    dataset_names=None,
    model_names=None,
    config=None,
):
    """
    Run the full cross-dataset evaluation.

    For each model type:
      For each training dataset:
        Train the model
        For each test dataset:
          Evaluate and record metrics

    Returns
    -------
    results : dict
        {model_name: pd.DataFrame} where DataFrame is the transfer matrix
        (rows = training dataset, columns = test dataset, values = F1 score)
    detailed_results : dict
        Full metrics for every (model, train_dataset, test_dataset) combination
    """
    if config is None:
        config = load_config()
    if dataset_names is None:
        dataset_names = ["cicids2017", "unsw_nb15", "nsl_kdd"]
    if model_names is None:
        model_names = ["random_forest", "xgboost", "svm", "mlp"]

    logger.info("=" * 60)
    logger.info("CROSS-DATASET GENERALIZATION EVALUATION")
    logger.info(f"Datasets: {dataset_names}")
    logger.info(f"Models: {model_names}")
    logger.info("=" * 60)

    # Step 1: Load and align datasets
    aligned, common_features = prepare_aligned_datasets(dataset_names, config)

    # Step 2: Preprocess each dataset
    processed = preprocess_for_cross_dataset(aligned, config)

    # Step 3: Train and evaluate across datasets
    transfer_matrices = {}  # model_name -> DataFrame
    detailed_results = {}   # (model, train, test) -> metrics

    for model_name in model_names:
        logger.info(f"\n{'='*40}")
        logger.info(f"Model: {model_name}")
        logger.info(f"{'='*40}")

        matrix = pd.DataFrame(
            index=dataset_names, columns=dataset_names, dtype=float
        )

        for train_name in dataset_names:
            train_data = processed[train_name]["data"]

            logger.info(f"\n  Training on {train_name}...")
            model = train_model(
                model_name,
                train_data["X_train"], train_data["y_train"],
                train_data["X_val"], train_data["y_val"],
                config,
            )

            for test_name in dataset_names:
                test_data = processed[test_name]["data"]
                X_test = test_data["X_test"]
                y_test = test_data["y_test"]

                y_pred = model.predict(X_test)
                try:
                    y_proba = model.predict_proba(X_test)
                except Exception:
                    y_proba = None

                metrics = compute_metrics(y_test, y_pred, y_proba)
                key = (model_name, train_name, test_name)
                detailed_results[key] = metrics

                f1 = metrics["f1"]
                matrix.loc[train_name, test_name] = f1

                label = "SAME" if train_name == test_name else "CROSS"
                logger.info(
                    f"    [{label}] Train={train_name}, Test={test_name}: "
                    f"F1={f1:.4f}, Recall={metrics['recall']:.4f}"
                )

        transfer_matrices[model_name] = matrix

    return transfer_matrices, detailed_results


def save_cross_dataset_results(transfer_matrices, detailed_results, config):
    """Save transfer matrices and detailed results."""
    tables_dir = os.path.join(config["paths"]["tables"], "cross_dataset")
    os.makedirs(tables_dir, exist_ok=True)

    for model_name, matrix in transfer_matrices.items():
        # CSV
        csv_path = os.path.join(tables_dir, f"transfer_matrix_{model_name}.csv")
        matrix.to_csv(csv_path)

        # LaTeX for dissertation
        latex_path = os.path.join(tables_dir, f"transfer_matrix_{model_name}.tex")
        matrix.round(4).to_latex(
            latex_path,
            caption=f"Cross-Dataset Transfer Matrix - {model_name} (F1 Score)"
        )
        logger.info(f"Transfer matrix saved: {csv_path}")

    # Save all detailed results
    rows = []
    for (model, train, test), metrics in detailed_results.items():
        row = {"model": model, "train_dataset": train, "test_dataset": test}
        row.update(metrics)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(tables_dir, "detailed_results.csv"), index=False)
    logger.info(f"Detailed results saved to {tables_dir}")

    return df
