"""
Train and evaluate all models in MULTI-CLASS mode (predict attack type).

Binary mode answers: "Is this an attack?"
Multi-class mode answers: "What KIND of attack is this?"

Multi-class is harder because:
- More classes to distinguish (5 for NSL-KDD, 10 for UNSW-NB15, 15 for CICIDS2017)
- Some attack types have very few samples (e.g., Heartbleed: 11 samples)
- The model must learn subtle differences between attack categories

Note: Autoencoder is excluded (only does binary anomaly detection).
"""
import sys, os, logging
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

from src.pipeline.train import run_experiment, load_config

config = load_config()

for dataset_name in ["nsl_kdd", "unsw_nb15", "cicids2017"]:
    print(f"\n{'='*60}")
    print(f"MULTI-CLASS Training: {dataset_name}")
    print(f"{'='*60}")
    run_experiment(dataset_name, config, binary=False)

print("\nMulti-class training complete!")
