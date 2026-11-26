"""
SHAP Explainability for Intrusion Detection
=============================================
Uses SHAP (SHapley Additive exPlanations) to explain model predictions.

Why explainability matters in cybersecurity:
- Security analysts need to understand WHY a flow was flagged as malicious
- "The model says it's an attack" is not actionable; "the model says it's
  an attack because of abnormal packet size and high SYN flag count" IS
- Explainability builds trust: analysts can validate if the model's reasoning
  makes sense from a security perspective
- Helps identify if the model learned real attack patterns vs dataset artifacts

SHAP overview:
- Based on Shapley values from cooperative game theory
- Each feature gets a "contribution score" for each prediction
- Positive SHAP value = pushes prediction toward "attack"
- Negative SHAP value = pushes prediction toward "benign"
- The sum of all SHAP values equals the model's output (additive)

TreeSHAP vs KernelSHAP:
- TreeSHAP: Fast, exact algorithm for tree-based models (RF, XGBoost)
- KernelSHAP: Model-agnostic but slower, used for neural networks
"""

import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import logging

logger = logging.getLogger(__name__)


class SHAPExplainer:
    """
    Wrapper for SHAP explanations across different model types.
    """

    def __init__(self, model, model_name, feature_names, config):
        """
        Parameters
        ----------
        model : trained model instance
            Must have predict() or predict_proba()
        model_name : str
            Type of model ('random_forest', 'xgboost', 'svm', 'mlp', 'autoencoder')
        feature_names : list of str
            Names of input features
        config : dict
            Full configuration (for max_shap_samples, etc.)
        """
        self.model = model
        self.model_name = model_name
        self.feature_names = feature_names
        self.config = config["explainability"]
        self.explainer = None
        self.shap_values = None

    def _create_explainer(self, X_background):
        """
        Create the appropriate SHAP explainer based on model type.

        TreeSHAP is used for tree models (fast and exact).
        KernelSHAP is used for all other models (slower but universal).
        """
        if self.model_name in ("random_forest", "xgboost"):
            # TreeSHAP: exact, fast for tree-based models
            self.explainer = shap.TreeExplainer(self.model.model)
            logger.info(f"Created TreeExplainer for {self.model_name}")
        else:
            # KernelSHAP: model-agnostic, uses a background dataset
            max_bg = self.config["max_background_samples"]
            if len(X_background) > max_bg:
                indices = np.random.choice(len(X_background), max_bg, replace=False)
                X_background = X_background[indices]

            # Use predict_proba as the model function
            self.explainer = shap.KernelExplainer(
                self.model.predict_proba, X_background
            )
            logger.info(
                f"Created KernelExplainer for {self.model_name} "
                f"(background: {len(X_background)} samples)"
            )

    def compute_shap_values(self, X_explain, X_background=None):
        """
        Compute SHAP values for the given samples.

        Parameters
        ----------
        X_explain : np.ndarray
            Samples to explain (shape: n_samples x n_features)
        X_background : np.ndarray
            Background dataset for KernelSHAP (not needed for TreeSHAP)

        Returns
        -------
        shap_values : np.ndarray
            SHAP values (shape depends on model type and n_classes)
        """
        max_samples = self.config["max_shap_samples"]
        if len(X_explain) > max_samples:
            logger.info(f"Subsampling {len(X_explain)} -> {max_samples} for SHAP")
            indices = np.random.choice(len(X_explain), max_samples, replace=False)
            X_explain = X_explain[indices]

        if self.explainer is None:
            if X_background is None:
                X_background = X_explain
            self._create_explainer(X_background)

        logger.info(f"Computing SHAP values for {len(X_explain)} samples...")
        self.shap_values = self.explainer.shap_values(X_explain)
        self.X_explain = X_explain

        return self.shap_values

    def plot_summary(self, save_path=None, class_index=1):
        """
        SHAP Summary Plot (beeswarm).

        Shows the impact of each feature on model predictions.
        - Each dot is one sample
        - X-axis: SHAP value (impact on prediction)
        - Color: feature value (red=high, blue=low)
        - Features sorted by importance (top = most important)

        For IDS interpretation:
        - Features at the top are what the model relies on most
        - If "Packet Length Mean" has high SHAP when red (high value),
          it means large packets push the prediction toward "attack"
        """
        if self.shap_values is None:
            raise ValueError("Call compute_shap_values() first")

        # For multi-output, select the attack class
        sv = self.shap_values
        if isinstance(sv, list):
            sv = sv[class_index]
        elif isinstance(sv, np.ndarray) and sv.ndim == 3:
            sv = sv[:, :, class_index]

        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            sv, self.X_explain,
            feature_names=self.feature_names,
            max_display=self.config["top_features"],
            show=False,
        )
        plt.title(f"SHAP Feature Importance - {self.model_name}", fontsize=13)
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"SHAP summary plot saved to {save_path}")
        plt.close()

    def plot_bar(self, save_path=None, class_index=1):
        """
        SHAP Bar Plot: mean absolute SHAP value per feature.
        Simpler than beeswarm — shows overall feature importance ranking.
        """
        if self.shap_values is None:
            raise ValueError("Call compute_shap_values() first")

        sv = self.shap_values
        if isinstance(sv, list):
            sv = sv[class_index]
        elif isinstance(sv, np.ndarray) and sv.ndim == 3:
            sv = sv[:, :, class_index]

        # Compute mean absolute SHAP
        mean_abs_shap = np.abs(sv).mean(axis=0)
        feature_importance = pd.Series(mean_abs_shap, index=self.feature_names)
        feature_importance = feature_importance.sort_values(ascending=True)

        top_n = self.config["top_features"]
        feature_importance = feature_importance.tail(top_n)

        fig, ax = plt.subplots(figsize=(10, 8))
        feature_importance.plot(kind="barh", ax=ax, color="#1976D2")
        ax.set_xlabel("Mean |SHAP value|")
        ax.set_title(f"Top {top_n} Features by SHAP Importance - {self.model_name}")
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        return feature_importance

    def plot_force_single(self, sample_index=0, save_path=None, class_index=1):
        """
        SHAP Force Plot for a single prediction.

        Shows exactly which features pushed this specific prediction
        toward "attack" (red) or "benign" (blue).

        Use case: "Why was this specific network flow flagged?"
        """
        if self.shap_values is None:
            raise ValueError("Call compute_shap_values() first")

        sv = self.shap_values
        if isinstance(sv, list):
            sv = sv[class_index]
        elif isinstance(sv, np.ndarray) and sv.ndim == 3:
            sv = sv[:, :, class_index]

        expected_value = self.explainer.expected_value
        if isinstance(expected_value, (list, np.ndarray)):
            expected_value = expected_value[class_index]

        fig = shap.force_plot(
            expected_value,
            sv[sample_index],
            self.X_explain[sample_index],
            feature_names=self.feature_names,
            matplotlib=True,
            show=False,
        )

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    def get_top_features(self, n=10, class_index=1):
        """
        Return the top N most important features with their mean SHAP values.
        Useful for programmatic analysis and tables in the dissertation.
        """
        sv = self.shap_values
        if isinstance(sv, list):
            sv = sv[class_index]
        elif isinstance(sv, np.ndarray) and sv.ndim == 3:
            sv = sv[:, :, class_index]

        mean_abs_shap = np.abs(sv).mean(axis=0)
        feature_importance = pd.DataFrame({
            "feature": self.feature_names,
            "mean_abs_shap": mean_abs_shap,
        }).sort_values("mean_abs_shap", ascending=False).head(n)

        return feature_importance


def run_shap_analysis(models, data, dataset_name, config):
    """
    Run SHAP analysis for all models on a dataset.

    Parameters
    ----------
    models : dict
        {model_name: trained_model}
    data : dict
        Preprocessed data with X_test, y_test, feature_names
    dataset_name : str
    config : dict

    Returns
    -------
    dict : {model_name: SHAPExplainer} with computed SHAP values
    """
    figures_dir = os.path.join(config["paths"]["figures"], dataset_name, "shap")
    tables_dir = os.path.join(config["paths"]["tables"], dataset_name, "shap")
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    X_test = data["X_test"]
    feature_names = data["feature_names"]
    X_train = data["X_train"]  # Used as background for KernelSHAP

    explainers = {}

    # Skip autoencoder and ensemble for SHAP (autoencoder has no standard predict_proba
    # that SHAP can easily use, ensemble is just an average of others)
    shap_models = {k: v for k, v in models.items()
                   if k not in ("autoencoder", "ensemble")}

    for model_name, model in shap_models.items():
        logger.info(f"\n{'='*40}")
        logger.info(f"SHAP Analysis: {model_name}")
        logger.info(f"{'='*40}")

        explainer = SHAPExplainer(model, model_name, feature_names, config)
        explainer.compute_shap_values(X_test, X_background=X_train)

        # Summary plot (beeswarm)
        explainer.plot_summary(
            save_path=os.path.join(figures_dir, f"summary_{model_name}.png")
        )

        # Bar plot
        importance = explainer.plot_bar(
            save_path=os.path.join(figures_dir, f"bar_{model_name}.png")
        )

        # Force plot for a sample attack prediction
        y_pred = model.predict(X_test)
        attack_indices = np.where(y_pred == 1)[0]
        if len(attack_indices) > 0:
            explainer.plot_force_single(
                sample_index=0,
                save_path=os.path.join(figures_dir, f"force_{model_name}_attack.png")
            )

        # Save top features table
        top_features = explainer.get_top_features(n=20)
        top_features.to_csv(
            os.path.join(tables_dir, f"top_features_{model_name}.csv"), index=False
        )

        explainers[model_name] = explainer

    # Compare top features across models
    _compare_feature_importance(explainers, tables_dir, figures_dir)

    return explainers


def _compare_feature_importance(explainers, tables_dir, figures_dir):
    """
    Compare which features each model considers most important.
    Highlights consensus (features all models agree on) and disagreements.
    """
    all_top = {}
    for model_name, exp in explainers.items():
        top = exp.get_top_features(n=10)
        all_top[model_name] = set(top["feature"].tolist())

    # Find features that appear in all models' top 10
    if all_top:
        consensus = set.intersection(*all_top.values())
        logger.info(f"Consensus top features (all models): {consensus}")

        # Save comparison
        comparison_data = []
        for model_name, exp in explainers.items():
            top = exp.get_top_features(n=10)
            for _, row in top.iterrows():
                comparison_data.append({
                    "model": model_name,
                    "feature": row["feature"],
                    "mean_abs_shap": row["mean_abs_shap"],
                })

        df = pd.DataFrame(comparison_data)
        df.to_csv(os.path.join(tables_dir, "feature_importance_comparison.csv"), index=False)

        # Pivot table for heatmap
        pivot = df.pivot_table(
            index="feature", columns="model", values="mean_abs_shap", fill_value=0
        )
        # Keep only features that appear in at least one model's top 10
        fig, ax = plt.subplots(figsize=(12, 8))
        import seaborn as sns
        sns.heatmap(pivot, annot=True, fmt=".4f", cmap="YlOrRd", ax=ax)
        ax.set_title("Feature Importance Comparison Across Models")
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, "importance_comparison_heatmap.png"),
                     dpi=150, bbox_inches="tight")
        plt.close()
