"""Run SHAP explainability analysis on all datasets."""
import sys, os, logging
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

from src.data.loader import load_dataset
from src.data.preprocessor import DataPreprocessor, load_config
from src.models.traditional import RandomForestModel, XGBoostModel
from src.security.explainability import run_shap_analysis

config = load_config()

# Run SHAP on each dataset (using RF and XGBoost — TreeSHAP is fast)
for dataset_name in ["nsl_kdd", "unsw_nb15", "cicids2017"]:
    print(f"\n{'='*60}")
    print(f"SHAP Analysis: {dataset_name}")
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

    # Run SHAP (TreeSHAP for these two — fast)
    run_shap_analysis(models, data, dataset_name, config)

print("\nSHAP analysis complete!")
