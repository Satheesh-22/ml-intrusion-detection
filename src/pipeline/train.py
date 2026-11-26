"""
Training Orchestrator
=====================
Coordinates loading data, preprocessing, training all models,
evaluating them, and saving results. This is the main entry point
for running experiments.

Usage:
    python -m src.pipeline.train --dataset cicids2017 --binary
    python -m src.pipeline.train --dataset all --multiclass
"""

import argparse
import os
import sys
import json
import logging
import numpy as np
import pandas as pd
import yaml
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.data.loader import load_dataset
from src.data.preprocessor import DataPreprocessor
from src.models.traditional import RandomForestModel, XGBoostModel, SVMModel
from src.models.neural import MLPModel
from src.models.autoencoder import AutoencoderModel
from src.models.ensemble import VotingEnsemble
from src.evaluation.metrics import compute_metrics, compute_per_class_metrics, metrics_to_dataframe

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)


def load_config(config_path="config/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def train_all_models(data, config, binary=True):
    """
    Train all 6 models on the preprocessed data.

    Parameters
    ----------
    data : dict
        Output of DataPreprocessor.preprocess() containing X_train, y_train, etc.
    config : dict
        Full configuration
    binary : bool
        Binary (benign/attack) or multi-class (attack types)

    Returns
    -------
    dict : {model_name: trained_model_instance}
    """
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_val = data["X_val"]
    y_val = data["y_val"]

    n_classes = len(np.unique(y_train))
    logger.info(f"Training models: {n_classes} classes, {X_train.shape[1]} features")

    models = {}

    # 1. Random Forest
    logger.info("=" * 60)
    logger.info("Training Random Forest...")
    rf = RandomForestModel(config)
    rf.fit(X_train, y_train)
    models["random_forest"] = rf

    # 2. XGBoost
    logger.info("=" * 60)
    logger.info("Training XGBoost...")
    xgb = XGBoostModel(config, n_classes=n_classes)
    xgb.fit(X_train, y_train, X_val, y_val)
    models["xgboost"] = xgb

    # 3. SVM
    logger.info("=" * 60)
    logger.info("Training SVM...")
    svm = SVMModel(config)
    svm.fit(X_train, y_train)
    models["svm"] = svm

    # 4. MLP
    logger.info("=" * 60)
    logger.info("Training MLP...")
    mlp = MLPModel(config, n_classes=n_classes)
    mlp.fit(X_train, y_train, X_val, y_val)
    models["mlp"] = mlp

    # 5. Autoencoder (only for binary classification)
    if binary:
        logger.info("=" * 60)
        logger.info("Training Autoencoder...")
        ae = AutoencoderModel(config)
        ae.fit(X_train, y_train, X_val, y_val)
        models["autoencoder"] = ae

    # 6. Voting Ensemble (uses top 3 models from config)
    logger.info("=" * 60)
    logger.info("Building Ensemble...")
    ensemble_model_names = config["models"]["ensemble"]["base_models"]
    ensemble_base = {name: models[name] for name in ensemble_model_names if name in models}
    ensemble = VotingEnsemble(ensemble_base, config)
    models["ensemble"] = ensemble

    return models


def evaluate_all_models(models, data, config):
    """
    Evaluate all trained models on the test set.

    Returns
    -------
    dict : {model_name: metrics_dict}
    dict : {model_name: y_proba} (for ROC curves)
    """
    X_test = data["X_test"]
    y_test = data["y_test"]
    average = config["evaluation"]["average"]

    all_metrics = {}
    all_probas = {}

    for name, model in models.items():
        logger.info(f"Evaluating {name}...")
        y_pred = model.predict(X_test)

        try:
            y_proba = model.predict_proba(X_test)
            all_probas[name] = y_proba
        except Exception:
            y_proba = None

        metrics = compute_metrics(y_test, y_pred, y_proba, average=average)
        metrics["training_time"] = getattr(model, "training_time", None)
        all_metrics[name] = metrics

        # Log key metrics
        logger.info(
            f"  {name}: F1={metrics['f1']:.4f}, "
            f"Precision={metrics['precision']:.4f}, "
            f"Recall={metrics['recall']:.4f}, "
            f"ROC-AUC={metrics.get('roc_auc', 'N/A')}"
        )

    return all_metrics, all_probas


def save_results(all_metrics, dataset_name, binary, config):
    """Save metrics to CSV and JSON for later analysis."""
    tables_dir = config["paths"]["tables"]
    os.makedirs(tables_dir, exist_ok=True)

    mode = "binary" if binary else "multiclass"
    prefix = f"{dataset_name}_{mode}"

    # Save as DataFrame
    df = metrics_to_dataframe(all_metrics)
    csv_path = os.path.join(tables_dir, f"{prefix}_results.csv")
    df.to_csv(csv_path)
    logger.info(f"Results table saved to {csv_path}")

    # Save as JSON (more detailed)
    json_path = os.path.join(tables_dir, f"{prefix}_results.json")
    # Convert non-serializable values
    serializable = {}
    for model_name, metrics in all_metrics.items():
        serializable[model_name] = {
            k: float(v) if isinstance(v, (np.floating, float)) else v
            for k, v in metrics.items()
            if v is not None
        }
    with open(json_path, "w") as f:
        json.dump(serializable, f, indent=2)

    return df


def save_models(models, dataset_name, config):
    """Save all trained models."""
    models_dir = os.path.join(config["paths"]["models"], dataset_name)
    os.makedirs(models_dir, exist_ok=True)

    for name, model in models.items():
        try:
            model.save(models_dir)
        except Exception as e:
            logger.warning(f"Could not save model '{name}': {e}")


def run_experiment(dataset_name, config, binary=True):
    """
    Run a full experiment: load -> preprocess -> train -> evaluate -> save.

    Parameters
    ----------
    dataset_name : str
        Dataset to use (e.g., 'cicids2017')
    config : dict
        Full configuration
    binary : bool
        Binary or multi-class classification

    Returns
    -------
    all_metrics : dict of metrics per model
    models : dict of trained model instances
    data : dict of preprocessed data splits
    """
    mode = "binary" if binary else "multi-class"
    logger.info(f"{'='*60}")
    logger.info(f"EXPERIMENT: {dataset_name} ({mode})")
    logger.info(f"{'='*60}")

    total_start = time.time()

    # 1. Load data
    logger.info("Step 1: Loading dataset...")
    df = load_dataset(dataset_name)

    # 2. Preprocess
    logger.info("Step 2: Preprocessing...")
    preprocessor = DataPreprocessor(config)

    # For binary: use 'label' column (already 0/1)
    # For multi-class: use 'attack_type' column
    label_col = "label" if binary else "attack_type"
    data = preprocessor.preprocess(df, label_column=label_col, binary=binary)

    # Save preprocessor for inference later
    preprocessor.save(os.path.join(config["paths"]["models"], dataset_name))

    # 3. Train
    logger.info("Step 3: Training models...")
    models = train_all_models(data, config, binary=binary)

    # 4. Evaluate
    logger.info("Step 4: Evaluating models...")
    all_metrics, all_probas = evaluate_all_models(models, data, config)

    # 5. Save
    logger.info("Step 5: Saving results...")
    results_df = save_results(all_metrics, dataset_name, binary, config)
    save_models(models, dataset_name, config)

    total_time = time.time() - total_start
    logger.info(f"\nExperiment completed in {total_time:.1f}s")
    logger.info(f"\nResults summary:\n{results_df.to_string()}")

    return all_metrics, models, data, all_probas


def main():
    parser = argparse.ArgumentParser(description="Train ML models for intrusion detection")
    parser.add_argument(
        "--dataset", type=str, default="cicids2017",
        choices=["cicids2017", "unsw_nb15", "nsl_kdd", "all"],
        help="Dataset to train on"
    )
    parser.add_argument(
        "--binary", action="store_true", default=True,
        help="Binary classification (default)"
    )
    parser.add_argument(
        "--multiclass", action="store_true",
        help="Multi-class classification (attack types)"
    )
    parser.add_argument(
        "--config", type=str, default="config/config.yaml",
        help="Path to config file"
    )
    args = parser.parse_args()

    config = load_config(args.config)
    binary = not args.multiclass

    if args.dataset == "all":
        datasets = ["cicids2017", "unsw_nb15", "nsl_kdd"]
    else:
        datasets = [args.dataset]

    for dataset_name in datasets:
        run_experiment(dataset_name, config, binary=binary)


if __name__ == "__main__":
    main()
