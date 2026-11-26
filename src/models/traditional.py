"""
Traditional Machine Learning Models for Intrusion Detection
============================================================
Wrappers around scikit-learn and XGBoost classifiers with a
consistent interface: fit(), predict(), predict_proba(), save(), load().

Why these models?
- Random Forest: Robust to noisy features, handles mixed data, fast training.
  Often a top performer on tabular cybersecurity data.
- XGBoost: Gradient boosting typically achieves the best accuracy on tabular
  data. Handles imbalanced classes well with scale_pos_weight.
- SVM: Classic ML baseline with strong theoretical foundations.
  Struggles with very large datasets (O(n^2) training), so we subsample.
"""

import numpy as np
import joblib
import os
import time
import logging
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)


class BaseModel:
    """
    Base class providing a consistent interface for all models.
    Every model must implement: fit, predict, predict_proba.
    """

    def __init__(self, name, config):
        self.name = name
        self.config = config
        self.model = None
        self.training_time = None
        self.is_fitted = False

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        raise NotImplementedError

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        filepath = os.path.join(path, f"{self.name}.joblib")
        joblib.dump(self.model, filepath)
        logger.info(f"Model '{self.name}' saved to {filepath}")

    def load(self, path):
        filepath = os.path.join(path, f"{self.name}.joblib")
        self.model = joblib.load(filepath)
        self.is_fitted = True
        logger.info(f"Model '{self.name}' loaded from {filepath}")

    def _log_training(self, n_samples):
        logger.info(
            f"[{self.name}] Trained on {n_samples} samples in {self.training_time:.1f}s"
        )


class RandomForestModel(BaseModel):
    """
    Random Forest classifier.

    How it works:
    - Builds many decision trees on random subsets of data and features
    - Each tree votes on the class; majority vote wins
    - Resistant to overfitting because individual tree errors cancel out

    Why it's good for IDS:
    - Handles the mix of continuous (byte counts) and categorical (protocol) features
    - Fast training and prediction, even on millions of flows
    - Feature importance tells us which network features matter most
    """

    def __init__(self, config):
        super().__init__("random_forest", config)
        params = config["models"]["random_forest"]
        self.model = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            min_samples_leaf=params["min_samples_leaf"],
            n_jobs=params["n_jobs"],
            random_state=config["random_seed"],
            class_weight="balanced",  # Helps with imbalanced attack classes
        )

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        start = time.time()
        self.model.fit(X_train, y_train)
        self.training_time = time.time() - start
        self.is_fitted = True
        self._log_training(len(X_train))
        return self


class XGBoostModel(BaseModel):
    """
    XGBoost (eXtreme Gradient Boosting) classifier.

    How it works:
    - Builds trees sequentially, each correcting errors of the previous ones
    - Uses gradient descent to minimize a loss function
    - Regularization prevents overfitting

    Why it's good for IDS:
    - Typically best accuracy on structured/tabular data
    - Built-in handling of missing values
    - scale_pos_weight handles class imbalance natively
    """

    def __init__(self, config, n_classes=2):
        super().__init__("xgboost", config)
        params = config["models"]["xgboost"]

        # XGBoost objective depends on number of classes
        if n_classes == 2:
            objective = "binary:logistic"
            eval_metric = "logloss"
        else:
            objective = "multi:softprob"
            eval_metric = "mlogloss"

        self.model = XGBClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            learning_rate=params["learning_rate"],
            subsample=params["subsample"],
            colsample_bytree=params["colsample_bytree"],
            n_jobs=params["n_jobs"],
            random_state=config["random_seed"],
            objective=objective,
            eval_metric=eval_metric,
            use_label_encoder=False,
        )

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        start = time.time()
        fit_params = {}
        if X_val is not None and y_val is not None:
            fit_params["eval_set"] = [(X_val, y_val)]
            fit_params["verbose"] = False
        self.model.fit(X_train, y_train, **fit_params)
        self.training_time = time.time() - start
        self.is_fitted = True
        self._log_training(len(X_train))
        return self


class SVMModel(BaseModel):
    """
    Support Vector Machine classifier.

    How it works:
    - Finds the hyperplane that best separates classes in feature space
    - RBF kernel maps data to higher dimensions where it becomes separable
    - The 'C' parameter controls the tradeoff between margin width and errors

    Why it's included:
    - Classic ML algorithm, good for comparison in academic work
    - Strong performance on smaller, well-separated datasets
    - Limitation: O(n^2) to O(n^3) training time — we subsample large datasets

    Note: SVM's predict_proba uses Platt scaling (sigmoid calibration),
    which is slower and approximate. We enable probability=True for
    consistency with other models' ROC-AUC computation.
    """

    def __init__(self, config):
        super().__init__("svm", config)
        params = config["models"]["svm"]
        self.max_train_samples = params.get("max_train_samples", 50000)
        self.model = SVC(
            kernel=params["kernel"],
            C=params["C"],
            gamma=params["gamma"],
            probability=True,  # Needed for predict_proba / ROC-AUC
            random_state=config["random_seed"],
            class_weight="balanced",
        )

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        # Subsample if dataset is too large (SVM is O(n^2))
        n_samples = len(X_train)
        if n_samples > self.max_train_samples:
            logger.info(
                f"[SVM] Subsampling {n_samples} -> {self.max_train_samples} "
                f"(SVM scales poorly with large datasets)"
            )
            rng = np.random.RandomState(42)
            indices = rng.choice(n_samples, self.max_train_samples, replace=False)
            X_train = X_train[indices]
            y_train = y_train[indices]

        start = time.time()
        self.model.fit(X_train, y_train)
        self.training_time = time.time() - start
        self.is_fitted = True
        self._log_training(len(X_train))
        return self


# =========================================================================
# Factory function
# =========================================================================

TRADITIONAL_MODELS = {
    "random_forest": RandomForestModel,
    "xgboost": XGBoostModel,
    "svm": SVMModel,
}


def create_traditional_model(name, config, **kwargs):
    """Create a traditional ML model by name."""
    if name not in TRADITIONAL_MODELS:
        raise ValueError(f"Unknown model: {name}. Available: {list(TRADITIONAL_MODELS.keys())}")
    return TRADITIONAL_MODELS[name](config, **kwargs)
