"""Run adversarial robustness testing."""
import sys, os, logging
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

from src.data.loader import load_dataset
from src.data.preprocessor import DataPreprocessor, load_config
from src.models.traditional import RandomForestModel, XGBoostModel, SVMModel
from src.models.neural import MLPModel
from src.security.adversarial import run_adversarial_evaluation

config = load_config()

# Run adversarial testing on NSL-KDD first (smallest, fastest)
# Then UNSW-NB15. Skip CICIDS2017 for adversarial (too large, too slow).
for dataset_name in ["nsl_kdd", "unsw_nb15"]:
    print(f"\n{'='*60}")
    print(f"Adversarial Testing: {dataset_name}")
    print(f"{'='*60}")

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

    mlp = MLPModel(config, n_classes=2)
    mlp.load(models_dir)
    models["mlp"] = mlp

    # Run adversarial evaluation
    run_adversarial_evaluation(models, data, dataset_name, config)

print("\nAdversarial testing complete!")
