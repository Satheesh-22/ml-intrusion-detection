# Detectarea atacurilor informatice folosind tehnici de Machine Learning

Master's dissertation — Cybersecurity, 2026

ML-based Intrusion Detection System that compares 6 classification models across 3 public datasets, with three security-focused contributions: adversarial robustness testing, cross-dataset generalization, and SHAP explainability.

## Quick Start

```bash
# 1. Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download datasets (place in data/raw/)
#    - NSL-KDD: data/raw/nsl_kdd/KDDTrain+.txt, KDDTest+.txt
#    - UNSW-NB15: data/raw/unsw_nb15/UNSW_NB15_training-set.csv, UNSW_NB15_testing-set.csv
#    - CICIDS2017: data/raw/cicids2017/*.csv (8 CSV files)

# 4. Train all models on all datasets
python -m src.pipeline.train --dataset all

# 5. Generate figures, SHAP, adversarial, cross-dataset results
python scripts/run_figures.py
python scripts/run_shap.py
python scripts/run_adversarial.py
python scripts/run_cross_dataset.py

# 6. Launch dashboard
streamlit run dashboard/app.py
```

## Datasets

| Dataset | Year | Samples | Features | Attack Types |
|---------|------|---------|----------|-------------|
| NSL-KDD | 2009 | 148K | 41 | DoS, Probe, R2L, U2R |
| UNSW-NB15 | 2015 | 257K | 49 | Fuzzers, Backdoors, DoS, Exploits, etc. |
| CICIDS2017 | 2017 | 2.8M | 78 | DoS, DDoS, Brute Force, Web Attacks, etc. |

## Models

| Model | Type | Notes |
|-------|------|-------|
| Random Forest | Ensemble (bagging) | 200 trees, class_weight=balanced |
| XGBoost | Ensemble (boosting) | Early stopping on validation loss |
| SVM | Kernel method | RBF kernel, subsamples >50K samples |
| MLP | Neural network | 128→64→32 hidden layers, dropout=0.3 |
| Autoencoder | Anomaly detection | Trains on benign only, flags by reconstruction error |
| Voting Ensemble | Meta-model | Soft voting over RF + XGBoost + MLP |

## Three Security Contributions

### 1. Cross-Dataset Generalization
Train on dataset A, test on B and C. Produces 3x3 transfer matrices per model. Tests whether models learn general attack patterns or just memorize dataset-specific artifacts.

### 2. Explainability (SHAP)
TreeSHAP for tree models, KernelSHAP for neural. Generates global feature importance (beeswarm, bar plots) and local per-prediction explanations (force plots). Shows security analysts *why* each flow was flagged.

### 3. Adversarial Robustness
Uses IBM ART library to generate FGSM and PGD adversarial samples. Measures detection rate degradation under evasion attacks. Compares tree-based vs neural network robustness.

## Project Structure

```
├── config/config.yaml          # All hyperparameters and paths
├── src/
│   ├── data/                   # Loaders, preprocessor, feature alignment
│   ├── models/                 # RF, XGBoost, SVM, MLP, Autoencoder, Ensemble
│   ├── evaluation/             # Metrics, cross-dataset, comparison plots
│   ├── security/               # Adversarial (ART), explainability (SHAP)
│   └── pipeline/               # Train, evaluate, detect orchestrators
├── scripts/                    # Runner scripts for each analysis
├── notebooks/                  # 7 walkthrough notebooks (01-07)
├── dashboard/                  # Streamlit multi-page dashboard
│   └── pages/                  # Datasets, Training, Comparison, SHAP, Adversarial, Detection
└── results/
    ├── figures/                # All generated plots (75+ PNG files)
    └── tables/                 # CSV, JSON, LaTeX tables for the dissertation
```

## Notebooks

| # | Notebook | Topic |
|---|----------|-------|
| 01 | data_exploration | EDA: distributions, quality, correlations |
| 02 | preprocessing | Pipeline: clean, encode, split, normalize, SMOTE |
| 03 | model_training | Train all 6 models, compare results |
| 04 | evaluation | Confusion matrices, ROC curves, security metrics |
| 05 | cross_dataset | Transfer matrices, generalization analysis |
| 06 | explainability | SHAP summary, bar, force plots |
| 07 | adversarial | FGSM/PGD robustness, tree vs neural comparison |

## Key Design Decisions

- **Scaler fitted on train only** — prevents data leakage to test set
- **SMOTE on training only** — test set keeps original distribution
- **Autoencoder trains on benign only** — unsupervised anomaly detection approach
- **Feature alignment via intersection** — maps heterogeneous datasets to common space
- **Config-driven** — all hyperparameters in config.yaml, random seed=42 for reproducibility

## Running Detection on New Data

```bash
python -m src.pipeline.detect input.csv --model-name xgboost --model-dir results/models/cicids2017 --explain
```

Or use the dashboard's Detection Demo page to upload a CSV interactively.
