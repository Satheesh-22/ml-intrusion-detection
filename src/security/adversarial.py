"""
Adversarial Robustness Testing for IDS
=======================================
Tests whether trained intrusion detection models can be evaded by
adversarial perturbations — small modifications to attack traffic
that cause the model to misclassify it as benign.

Why this is critical for cybersecurity:
- A real attacker can craft traffic to evade ML-based detection
- If an IDS achieves 99% accuracy but drops to 30% under adversarial
  perturbation, it provides a false sense of security
- Testing robustness reveals which models are reliable in adversarial
  environments (which is the real-world scenario for any security tool)

Attack methods tested:
1. FGSM (Fast Gradient Sign Method):
   - Single-step attack, fast to compute
   - Perturbs features in the direction of the loss gradient
   - Think of it as: "what's the smallest change that fools the model?"

2. PGD (Projected Gradient Descent):
   - Multi-step iterative version of FGSM
   - Stronger attack, better approximation of the worst case
   - The standard benchmark for adversarial robustness

3. C&W (Carlini & Wagner) — optional:
   - Optimization-based attack, finds minimal perturbation
   - Very strong but slow to compute

We use IBM's ART (Adversarial Robustness Toolbox) library, which
provides standardized implementations of these attacks.

Important constraint: Perturbations must be realistic.
In network traffic, you can't have negative packet counts or fractional
flags. We clip adversarial samples to valid feature ranges.
"""

import numpy as np
import pandas as pd
import os
import time
import logging
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)


def load_config(config_path="config/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


class AdversarialTester:
    """
    Tests model robustness against adversarial evasion attacks.
    """

    def __init__(self, config):
        self.config = config
        self.adv_config = config["adversarial"]
        self.results = {}

    def _wrap_sklearn_model(self, model, model_name, n_features, n_classes):
        """
        Wrap a scikit-learn model for use with ART.
        ART requires models wrapped in its classifier interface.
        """
        from art.estimators.classification import SklearnClassifier
        return SklearnClassifier(model=model.model, clip_values=(0.0, 1.0))

    def _wrap_pytorch_model(self, model, n_features, n_classes):
        """Wrap a PyTorch model for ART."""
        from art.estimators.classification import PyTorchClassifier
        import torch.nn as nn
        import torch.optim as optim

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.model.parameters())

        return PyTorchClassifier(
            model=model.model,
            loss=criterion,
            optimizer=optimizer,
            input_shape=(n_features,),
            nb_classes=n_classes,
            clip_values=(0.0, 1.0),
        )

    def wrap_model(self, model, model_name, n_features, n_classes=2):
        """
        Wrap any model for use with ART's attack algorithms.
        """
        if model_name in ("random_forest", "xgboost", "svm"):
            return self._wrap_sklearn_model(model, model_name, n_features, n_classes)
        elif model_name == "mlp":
            return self._wrap_pytorch_model(model, n_features, n_classes)
        else:
            raise ValueError(f"Cannot wrap model '{model_name}' for adversarial testing")

    def generate_adversarial_samples(self, art_model, X_test, attack_name="fgsm"):
        """
        Generate adversarial samples using the specified attack.

        Parameters
        ----------
        art_model : ART classifier wrapper
        X_test : np.ndarray
            Clean test samples (attacks that were correctly detected)
        attack_name : str
            'fgsm' or 'pgd'

        Returns
        -------
        X_adv : np.ndarray
            Adversarial versions of X_test
        """
        attack_config = self.adv_config["attacks"].get(attack_name, {})

        if attack_name == "fgsm":
            from art.attacks.evasion import FastGradientMethod
            attack = FastGradientMethod(
                estimator=art_model,
                eps=attack_config.get("eps", 0.1),
            )
        elif attack_name == "pgd":
            from art.attacks.evasion import ProjectedGradientDescent
            attack = ProjectedGradientDescent(
                estimator=art_model,
                eps=attack_config.get("eps", 0.1),
                eps_step=attack_config.get("eps_step", 0.01),
                max_iter=attack_config.get("max_iter", 40),
            )
        else:
            raise ValueError(f"Unknown attack: {attack_name}")

        logger.info(f"Generating {attack_name.upper()} adversarial samples...")
        start = time.time()
        X_adv = attack.generate(x=X_test.astype(np.float32))
        elapsed = time.time() - start
        logger.info(f"Generated {len(X_adv)} adversarial samples in {elapsed:.1f}s")

        return X_adv

    def evaluate_robustness(self, model, model_name, X_test, y_test,
                            n_features, n_classes=2):
        """
        Full robustness evaluation for one model:
        1. Get baseline accuracy on clean attack samples
        2. Generate adversarial versions
        3. Measure detection rate drop

        Parameters
        ----------
        model : trained model instance
        model_name : str
        X_test : np.ndarray (should be normalized/preprocessed)
        y_test : np.ndarray
        n_features : int
        n_classes : int

        Returns
        -------
        dict : Results per attack method
        """
        max_samples = self.adv_config["max_attack_samples"]

        # Filter to only attack samples (we're testing evasion of attack detection)
        attack_mask = y_test == 1
        X_attacks = X_test[attack_mask]
        y_attacks = y_test[attack_mask]

        if len(X_attacks) > max_samples:
            indices = np.random.choice(len(X_attacks), max_samples, replace=False)
            X_attacks = X_attacks[indices]
            y_attacks = y_attacks[indices]

        logger.info(f"\n[{model_name}] Testing robustness on {len(X_attacks)} attack samples")

        # Baseline: detection rate on clean attack samples
        y_pred_clean = model.predict(X_attacks)
        clean_detection_rate = np.mean(y_pred_clean == 1)
        logger.info(f"  Clean detection rate: {clean_detection_rate:.4f}")

        # Wrap model for ART
        try:
            art_model = self.wrap_model(model, model_name, n_features, n_classes)
        except Exception as e:
            logger.error(f"Could not wrap {model_name} for ART: {e}")
            return {"clean_detection_rate": clean_detection_rate, "error": str(e)}

        results = {"clean_detection_rate": clean_detection_rate}

        # Test each attack
        for attack_name in self.adv_config["attacks"]:
            try:
                X_adv = self.generate_adversarial_samples(art_model, X_attacks, attack_name)

                # Measure detection rate on adversarial samples
                y_pred_adv = model.predict(X_adv)
                adv_detection_rate = np.mean(y_pred_adv == 1)
                evasion_rate = 1.0 - adv_detection_rate

                # How much perturbation was applied (L2 norm)
                perturbation = np.mean(np.sqrt(np.sum((X_adv - X_attacks) ** 2, axis=1)))

                results[attack_name] = {
                    "adversarial_detection_rate": adv_detection_rate,
                    "evasion_rate": evasion_rate,
                    "detection_drop": clean_detection_rate - adv_detection_rate,
                    "mean_perturbation_l2": perturbation,
                }

                logger.info(
                    f"  {attack_name.upper()}: "
                    f"Detection {clean_detection_rate:.4f} -> {adv_detection_rate:.4f} "
                    f"(drop: {clean_detection_rate - adv_detection_rate:.4f}, "
                    f"evasion: {evasion_rate:.4f})"
                )
            except Exception as e:
                logger.error(f"  {attack_name.upper()} failed: {e}")
                results[attack_name] = {"error": str(e)}

        return results


def run_adversarial_evaluation(models, data, dataset_name, config):
    """
    Run adversarial robustness testing for all compatible models.

    Parameters
    ----------
    models : dict
        {model_name: trained_model}
    data : dict
        Preprocessed data
    dataset_name : str
    config : dict

    Returns
    -------
    dict : {model_name: robustness_results}
    """
    figures_dir = os.path.join(config["paths"]["figures"], dataset_name, "adversarial")
    tables_dir = os.path.join(config["paths"]["tables"], dataset_name, "adversarial")
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    X_test = data["X_test"]
    y_test = data["y_test"]
    n_features = X_test.shape[1]
    n_classes = len(np.unique(y_test))

    tester = AdversarialTester(config)

    # Test models that ART can wrap (skip autoencoder and ensemble)
    testable_models = {k: v for k, v in models.items()
                       if k in ("random_forest", "xgboost", "svm", "mlp")}

    all_results = {}
    for model_name, model in testable_models.items():
        logger.info(f"\n{'='*50}")
        logger.info(f"Adversarial Testing: {model_name}")
        logger.info(f"{'='*50}")

        results = tester.evaluate_robustness(
            model, model_name, X_test, y_test, n_features, n_classes
        )
        all_results[model_name] = results

    # Save results
    _save_adversarial_results(all_results, tables_dir)
    _plot_adversarial_comparison(all_results, figures_dir)

    return all_results


def _save_adversarial_results(all_results, tables_dir):
    """Save adversarial results to CSV."""
    rows = []
    for model_name, results in all_results.items():
        row = {"model": model_name, "clean_detection_rate": results["clean_detection_rate"]}
        for attack_name, attack_results in results.items():
            if isinstance(attack_results, dict) and "adversarial_detection_rate" in attack_results:
                row[f"{attack_name}_detection_rate"] = attack_results["adversarial_detection_rate"]
                row[f"{attack_name}_evasion_rate"] = attack_results["evasion_rate"]
                row[f"{attack_name}_detection_drop"] = attack_results["detection_drop"]
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(tables_dir, "adversarial_results.csv"), index=False)
    df.to_latex(
        os.path.join(tables_dir, "adversarial_results.tex"),
        caption="Adversarial Robustness Results", index=False
    )
    logger.info(f"Adversarial results saved to {tables_dir}")


def _plot_adversarial_comparison(all_results, figures_dir):
    """
    Bar chart comparing detection rates before/after adversarial attacks
    across all models. The drop in detection rate reveals model vulnerability.
    """
    plot_data = []
    for model_name, results in all_results.items():
        clean = results["clean_detection_rate"]
        plot_data.append({
            "Model": model_name, "Condition": "Clean", "Detection Rate": clean
        })
        for attack_name, attack_results in results.items():
            if isinstance(attack_results, dict) and "adversarial_detection_rate" in attack_results:
                plot_data.append({
                    "Model": model_name,
                    "Condition": attack_name.upper(),
                    "Detection Rate": attack_results["adversarial_detection_rate"],
                })

    if not plot_data:
        return

    df = pd.DataFrame(plot_data)

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=df, x="Model", y="Detection Rate", hue="Condition", ax=ax)
    ax.set_title("Detection Rate: Clean vs Adversarial Samples", fontsize=13)
    ax.set_ylim(0, 1.05)
    ax.axhline(y=0.5, color="red", linestyle="--", alpha=0.5, label="Random guess")
    ax.legend(title="Condition")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "adversarial_comparison.png"),
                dpi=150, bbox_inches="tight")
    plt.close()

    # Also plot evasion rates
    evasion_data = []
    for model_name, results in all_results.items():
        for attack_name, attack_results in results.items():
            if isinstance(attack_results, dict) and "evasion_rate" in attack_results:
                evasion_data.append({
                    "Model": model_name,
                    "Attack": attack_name.upper(),
                    "Evasion Rate": attack_results["evasion_rate"],
                })

    if evasion_data:
        df_evasion = pd.DataFrame(evasion_data)
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(data=df_evasion, x="Model", y="Evasion Rate", hue="Attack", ax=ax)
        ax.set_title("Adversarial Evasion Rate by Model and Attack", fontsize=13)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, "evasion_rates.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()
