"""
Voting Ensemble for Intrusion Detection
========================================
Combines predictions from multiple models to improve robustness.

How it works (soft voting):
- Each model outputs class probabilities
- Probabilities are averaged across all models
- The class with the highest average probability wins

Why ensemble for IDS:
- Different models have different strengths:
  - Random Forest: good at capturing non-linear feature interactions
  - XGBoost: good at handling class imbalance and boosting weak patterns
  - MLP: good at learning complex decision boundaries
- Combining them reduces the chance that a single model's weakness
  leads to a missed detection
- In security, reducing false negatives (missed attacks) is critical
"""

import numpy as np
import logging

logger = logging.getLogger(__name__)


class VotingEnsemble:
    """
    Soft voting ensemble that averages predict_proba from base models.
    """

    def __init__(self, models, config=None):
        """
        Parameters
        ----------
        models : dict
            {model_name: model_instance} — already trained models
        config : dict, optional
            Full config (not currently used, reserved for weighted voting)
        """
        self.name = "ensemble"
        self.models = models
        self.config = config
        self.is_fitted = all(
            getattr(m, "is_fitted", False) for m in models.values()
        )
        self.training_time = sum(
            getattr(m, "training_time", 0) or 0 for m in models.values()
        )

    def predict_proba(self, X):
        """Average class probabilities across all base models."""
        probas = []
        for name, model in self.models.items():
            try:
                proba = model.predict_proba(X)
                probas.append(proba)
            except Exception as e:
                logger.warning(f"Ensemble: model '{name}' failed predict_proba: {e}")

        if not probas:
            raise RuntimeError("No models produced predictions")

        # Average probabilities
        avg_proba = np.mean(probas, axis=0)
        return avg_proba

    def predict(self, X):
        """Predict the class with highest average probability."""
        avg_proba = self.predict_proba(X)
        return np.argmax(avg_proba, axis=1)

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """No-op: ensemble uses pre-trained models."""
        logger.info(
            f"[Ensemble] Using {len(self.models)} pre-trained models: "
            f"{list(self.models.keys())}"
        )
        return self

    def save(self, path):
        """Ensemble doesn't save separately; base models are saved individually."""
        logger.info("Ensemble: base models should be saved individually")

    def load(self, path):
        logger.info("Ensemble: base models should be loaded individually")
