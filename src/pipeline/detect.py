"""
Detection Pipeline — Inference Module
=======================================
Loads a trained model and preprocessor, processes new data, and
outputs predictions with optional SHAP explanations.

This is the "production-like" component of the pipeline:
    New CSV data -> Preprocess -> Model -> Predictions + Explanations

Used by:
- The Streamlit dashboard's detection demo page
- Command-line inference on new data
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import joblib
import logging
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.data.preprocessor import DataPreprocessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(config_path="config/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


class DetectionPipeline:
    """
    End-to-end detection: load data -> preprocess -> predict -> explain.
    """

    def __init__(self, model_dir, model_name="random_forest", config=None):
        """
        Parameters
        ----------
        model_dir : str
            Directory containing saved model and preprocessor
            (e.g., results/models/cicids2017)
        model_name : str
            Which model to load
        config : dict, optional
        """
        if config is None:
            config = load_config()
        self.config = config
        self.model_name = model_name
        self.model_dir = model_dir

        # Load preprocessor
        self.preprocessor = DataPreprocessor(config)
        self.preprocessor.load(model_dir)

        # Load model
        self.model = self._load_model(model_name, model_dir)

        logger.info(
            f"Detection pipeline ready: model={model_name}, "
            f"features={len(self.preprocessor.feature_columns)}"
        )

    def _load_model(self, model_name, model_dir):
        """Load the appropriate model type."""
        if model_name in ("random_forest", "xgboost", "svm"):
            filepath = os.path.join(model_dir, f"{model_name}.joblib")
            model = joblib.load(filepath)
            # Wrap in a simple object with predict/predict_proba
            class ModelWrapper:
                def __init__(self, sklearn_model):
                    self.model = sklearn_model
                def predict(self, X):
                    return self.model.predict(X)
                def predict_proba(self, X):
                    return self.model.predict_proba(X)
            return ModelWrapper(model)

        elif model_name == "mlp":
            from src.models.neural import MLPModel
            mlp = MLPModel(self.config)
            mlp.load(model_dir)
            return mlp

        elif model_name == "autoencoder":
            from src.models.autoencoder import AutoencoderModel
            ae = AutoencoderModel(self.config)
            ae.load(model_dir)
            return ae

        else:
            raise ValueError(f"Unknown model: {model_name}")

    def predict(self, df):
        """
        Run detection on a DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            Raw network traffic data (same format as training data)

        Returns
        -------
        pd.DataFrame with added columns:
            - prediction: 0 (benign) or 1 (attack)
            - attack_probability: probability of being an attack
        """
        # Keep original for output
        result_df = df.copy()

        # Preprocess using the saved preprocessor
        # Apply same cleaning and encoding
        df_clean = self.preprocessor.clean(df, label_column=None)
        df_encoded = self.preprocessor.encode_categoricals(df_clean, label_column=None, fit=False)

        # Select only the features the model was trained on
        available_features = [f for f in self.preprocessor.feature_columns
                              if f in df_encoded.columns]
        missing_features = [f for f in self.preprocessor.feature_columns
                            if f not in df_encoded.columns]

        X = df_encoded[available_features].values

        # Fill missing features with 0
        if missing_features:
            logger.warning(f"Missing features (filled with 0): {missing_features}")
            zeros = np.zeros((len(X), len(missing_features)))
            X = np.hstack([X, zeros])

        # Normalize
        X_normalized = self.preprocessor.scaler.transform(X)

        # Predict
        predictions = self.model.predict(X_normalized)
        probabilities = self.model.predict_proba(X_normalized)

        result_df["prediction"] = predictions
        result_df["prediction_label"] = np.where(predictions == 1, "ATTACK", "BENIGN")
        result_df["attack_probability"] = probabilities[:, 1] if probabilities.ndim == 2 else probabilities

        return result_df

    def predict_with_explanation(self, df, top_n_features=5):
        """
        Predict with SHAP explanations for each flow.

        Returns
        -------
        pd.DataFrame with predictions + top contributing features per row
        """
        result_df = self.predict(df)

        # SHAP explanations (only for small batches — expensive)
        try:
            import shap
            from src.security.explainability import SHAPExplainer

            X_normalized = self.preprocessor.scaler.transform(
                df[self.preprocessor.feature_columns].values
            )

            explainer = SHAPExplainer(
                self.model, self.model_name,
                self.preprocessor.feature_columns, self.config
            )
            shap_values = explainer.compute_shap_values(X_normalized)

            # For each prediction, get top contributing features
            sv = shap_values
            if isinstance(sv, list):
                sv = sv[1]
            elif isinstance(sv, np.ndarray) and sv.ndim == 3:
                sv = sv[:, :, 1]
            explanations = []
            for i in range(len(df)):
                top_idx = np.argsort(np.abs(sv[i]))[-top_n_features:][::-1]
                top_feats = [
                    f"{self.preprocessor.feature_columns[j]}: {sv[i][j]:+.4f}"
                    for j in top_idx
                ]
                explanations.append(" | ".join(top_feats))

            result_df["explanation"] = explanations

        except Exception as e:
            logger.warning(f"Could not generate explanations: {e}")
            result_df["explanation"] = "N/A"

        return result_df


def main():
    parser = argparse.ArgumentParser(description="Run intrusion detection on new data")
    parser.add_argument("input_csv", help="Path to CSV file with network traffic")
    parser.add_argument("--model-dir", default="results/models/cicids2017")
    parser.add_argument("--model-name", default="random_forest")
    parser.add_argument("--output", default=None, help="Output CSV path")
    parser.add_argument("--explain", action="store_true", help="Include SHAP explanations")
    args = parser.parse_args()

    pipeline = DetectionPipeline(args.model_dir, args.model_name)
    df = pd.read_csv(args.input_csv)

    if args.explain:
        results = pipeline.predict_with_explanation(df)
    else:
        results = pipeline.predict(df)

    # Output
    if args.output:
        results.to_csv(args.output, index=False)
        logger.info(f"Results saved to {args.output}")
    else:
        # Print summary
        n_attacks = (results["prediction"] == 1).sum()
        n_benign = (results["prediction"] == 0).sum()
        print(f"\nDetection Results:")
        print(f"  Total flows: {len(results)}")
        print(f"  Benign: {n_benign} ({n_benign/len(results)*100:.1f}%)")
        print(f"  Attacks: {n_attacks} ({n_attacks/len(results)*100:.1f}%)")

        if n_attacks > 0:
            print(f"\n  Top attack flows:")
            attacks = results[results["prediction"] == 1].head(10)
            print(attacks[["prediction_label", "attack_probability"]].to_string())


if __name__ == "__main__":
    main()
