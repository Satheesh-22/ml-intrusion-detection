"""
Generate evaluation figures for MULTI-CLASS mode.

Produces per-dataset:
- Confusion matrices with all attack type labels
- Per-class precision/recall tables (which attacks are hard to detect?)
- Metrics comparison across models
"""
import sys, os, logging
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

from src.data.loader import load_dataset
from src.data.preprocessor import DataPreprocessor, load_config
from src.models.traditional import RandomForestModel, XGBoostModel, SVMModel
from src.models.neural import MLPModel
from src.models.ensemble import VotingEnsemble
from src.evaluation.metrics import (
    compute_metrics, compute_per_class_metrics,
    plot_confusion_matrix, metrics_to_dataframe,
)
from src.evaluation.comparison import plot_metrics_comparison
from src.pipeline.evaluate import generate_comparison_table

import numpy as np
import pandas as pd

config = load_config()

for dataset_name in ["nsl_kdd", "unsw_nb15", "cicids2017"]:
    print(f"\n{'='*60}")
    print(f"Multi-class Figures: {dataset_name}")
    print(f"{'='*60}")

    # Load and preprocess in multi-class mode
    df = load_dataset(dataset_name)
    preprocessor = DataPreprocessor(config)
    data = preprocessor.preprocess(df, label_column="attack_type", binary=False)

    n_classes = len(np.unique(data["y_train"]))
    label_encoder = data.get("label_encoder")
    label_names = list(label_encoder.classes_) if label_encoder else None
    print(f"  Classes ({n_classes}): {label_names}")

    # Load saved models from binary training, retrain for multiclass
    # (binary models can't predict multiple classes — must retrain)
    models = {}

    rf = RandomForestModel(config)
    rf.fit(data["X_train"], data["y_train"])
    models["random_forest"] = rf

    xgb = XGBoostModel(config, n_classes=n_classes)
    xgb.fit(data["X_train"], data["y_train"], data["X_val"], data["y_val"])
    models["xgboost"] = xgb

    svm = SVMModel(config)
    svm.fit(data["X_train"], data["y_train"])
    models["svm"] = svm

    mlp = MLPModel(config, n_classes=n_classes)
    mlp.fit(data["X_train"], data["y_train"], data["X_val"], data["y_val"])
    models["mlp"] = mlp

    ensemble = VotingEnsemble({"random_forest": rf, "xgboost": xgb, "mlp": mlp}, config)
    models["ensemble"] = ensemble

    # Output directories — separate from binary
    figures_dir = os.path.join(config["paths"]["figures"], dataset_name, "multiclass")
    tables_dir = os.path.join(config["paths"]["tables"], dataset_name, "multiclass")
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    X_test = data["X_test"]
    y_test = data["y_test"]

    all_metrics = {}
    for name, model in models.items():
        y_pred = model.predict(X_test)
        try:
            y_proba = model.predict_proba(X_test)
        except:
            y_proba = None

        # Compute overall metrics
        metrics = compute_metrics(y_test, y_pred, y_proba, average="weighted")
        metrics["training_time"] = getattr(model, "training_time", None)
        all_metrics[name] = metrics

        # Confusion matrix with attack type labels
        plot_confusion_matrix(
            y_test, y_pred,
            label_names=label_names,
            title=f"{name} - {dataset_name} (Multi-class)",
            save_path=os.path.join(figures_dir, f"confusion_matrix_{name}.png"),
        )

        # Per-class precision/recall table
        per_class = compute_per_class_metrics(y_test, y_pred, label_names)
        per_class.to_csv(os.path.join(tables_dir, f"per_class_{name}.csv"))
        print(f"  {name}: F1={metrics['f1']:.4f} (weighted)")

    # Metrics comparison bar chart
    plot_metrics_comparison(
        all_metrics, title=f"Multi-class Comparison - {dataset_name}",
        save_path=os.path.join(figures_dir, "metrics_comparison.png"),
    )

    # Save overall results
    results_df = metrics_to_dataframe(all_metrics)
    results_df.to_csv(os.path.join(tables_dir, "multiclass_results.csv"))

    # LaTeX table
    display_cols = ["accuracy", "precision", "recall", "f1"]
    if "roc_auc" in results_df.columns:
        display_cols.append("roc_auc")
    results_df[display_cols].round(4).to_latex(
        os.path.join(tables_dir, "multiclass_results.tex"),
        caption=f"Multi-class Model Comparison - {dataset_name}",
    )

print("\nMulti-class figures complete!")
