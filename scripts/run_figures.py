"""Generate all evaluation figures for the dissertation."""
import sys, os, json, logging
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

from src.data.loader import load_dataset
from src.data.preprocessor import DataPreprocessor, load_config
from src.models.traditional import RandomForestModel, XGBoostModel, SVMModel
from src.models.neural import MLPModel
from src.models.autoencoder import AutoencoderModel
from src.models.ensemble import VotingEnsemble
from src.evaluation.metrics import compute_metrics, plot_confusion_matrix, plot_roc_comparison
from src.evaluation.comparison import plot_metrics_comparison, plot_training_time_comparison
from src.pipeline.evaluate import generate_all_figures, generate_comparison_table

config = load_config()

for dataset_name in ["nsl_kdd", "unsw_nb15", "cicids2017"]:
    print(f"\n{'='*60}")
    print(f"Generating figures: {dataset_name}")
    print(f"{'='*60}")

    # Load and preprocess
    df = load_dataset(dataset_name)
    preprocessor = DataPreprocessor(config)
    data = preprocessor.preprocess(df, label_column="label", binary=True)

    # Load saved models instead of retraining
    models_dir = os.path.join(config["paths"]["models"], dataset_name)
    models = {}

    rf = RandomForestModel(config)
    rf.load(models_dir)
    models["random_forest"] = rf

    xgb = XGBoostModel(config, n_classes=2)
    xgb.load(models_dir)
    models["xgboost"] = xgb

    svm = SVMModel(config)
    svm.load(models_dir)
    models["svm"] = svm

    mlp = MLPModel(config, n_classes=2)
    mlp.load(models_dir)
    models["mlp"] = mlp

    ae = AutoencoderModel(config)
    ae.load(models_dir)
    models["autoencoder"] = ae

    ensemble = VotingEnsemble({"random_forest": rf, "xgboost": xgb, "mlp": mlp}, config)
    models["ensemble"] = ensemble

    # Generate all figures
    generate_all_figures(models, data, dataset_name, config, binary=True)

    # Compute metrics for comparison charts
    all_metrics = {}
    for name, model in models.items():
        y_pred = model.predict(data["X_test"])
        try:
            y_proba = model.predict_proba(data["X_test"])
        except:
            y_proba = None
        metrics = compute_metrics(data["y_test"], y_pred, y_proba)
        metrics["training_time"] = getattr(model, "training_time", None)
        all_metrics[name] = metrics

    figures_dir = os.path.join(config["paths"]["figures"], dataset_name)
    plot_metrics_comparison(
        all_metrics, title=f"Model Comparison - {dataset_name}",
        save_path=os.path.join(figures_dir, "metrics_comparison.png")
    )
    plot_training_time_comparison(
        all_metrics,
        save_path=os.path.join(figures_dir, "training_time.png")
    )
    generate_comparison_table(all_metrics, dataset_name, config, binary=True)

print("\nAll figures generated!")
