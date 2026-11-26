"""
Autoencoder for Anomaly-Based Intrusion Detection
===================================================
A fundamentally different approach from the classifiers above.

How it works:
1. Train ONLY on normal (benign) traffic
2. The autoencoder learns to compress and reconstruct normal patterns
3. At test time, attack traffic produces high reconstruction error
   because the model has never seen attack patterns
4. A threshold on reconstruction error separates normal from anomalous

Why this is valuable for IDS:
- Can detect NOVEL attacks it has never been trained on (zero-day detection)
- Doesn't require labeled attack data for training
- Mirrors how anomaly-based IDS works in practice: learn "normal",
  flag anything that deviates

Architecture:
    Input(78) -> Encoder[64, 32] -> Bottleneck(16) -> Decoder[32, 64] -> Output(78)

The bottleneck forces the network to learn a compressed representation.
Normal traffic compresses well; attacks don't.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import time
import os
import logging

logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class AutoencoderNetwork(nn.Module):
    """
    Symmetric autoencoder: encoder mirrors the decoder.

    Example with default config:
        Encoder: Input(78) -> 64 -> 32 -> Bottleneck(16)
        Decoder: Bottleneck(16) -> 32 -> 64 -> Output(78)
    """

    def __init__(self, input_dim, encoder_layers, bottleneck_dim, dropout):
        super().__init__()

        # Build encoder
        encoder_modules = []
        prev_dim = input_dim
        for hidden_dim in encoder_layers:
            encoder_modules.append(nn.Linear(prev_dim, hidden_dim))
            encoder_modules.append(nn.ReLU())
            encoder_modules.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        encoder_modules.append(nn.Linear(prev_dim, bottleneck_dim))
        encoder_modules.append(nn.ReLU())
        self.encoder = nn.Sequential(*encoder_modules)

        # Build decoder (mirror of encoder)
        decoder_modules = []
        prev_dim = bottleneck_dim
        for hidden_dim in reversed(encoder_layers):
            decoder_modules.append(nn.Linear(prev_dim, hidden_dim))
            decoder_modules.append(nn.ReLU())
            decoder_modules.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        decoder_modules.append(nn.Linear(prev_dim, input_dim))
        # No activation on output — we want to reconstruct raw feature values
        self.decoder = nn.Sequential(*decoder_modules)

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

    def encode(self, x):
        """Get the bottleneck representation (useful for visualization)."""
        return self.encoder(x)


class AutoencoderModel:
    """
    Anomaly detection wrapper around the autoencoder.

    Training: Uses only benign samples (y == 0).
    Prediction: Computes reconstruction error; above threshold = attack.
    """

    def __init__(self, config, input_dim=None):
        self.name = "autoencoder"
        self.config = config
        self.params = config["models"]["autoencoder"]
        self.input_dim = input_dim
        self.model = None
        self.threshold = None  # Set during fit based on validation data
        self.training_time = None
        self.is_fitted = False
        self.train_losses = []
        self.val_losses = []

    def _build_model(self, input_dim):
        self.input_dim = input_dim
        self.model = AutoencoderNetwork(
            input_dim=input_dim,
            encoder_layers=self.params["encoder_layers"],
            bottleneck_dim=self.params["bottleneck_dim"],
            dropout=self.params["dropout"],
        ).to(DEVICE)

    def _compute_reconstruction_error(self, X):
        """
        Compute per-sample Mean Squared Error between input and reconstruction.
        High error = the sample doesn't match learned normal patterns = likely attack.
        """
        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X).to(DEVICE)
            reconstructed = self.model(X_t)
            # MSE per sample (mean across features)
            mse = torch.mean((X_t - reconstructed) ** 2, dim=1)
        return mse.cpu().numpy()

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """
        Train on benign traffic only, then set threshold using validation data.

        The threshold is set at the configured percentile of reconstruction
        errors on the validation set's benign samples. Anything above this
        threshold during prediction is classified as an attack.
        """
        # Filter to benign samples only for training
        benign_mask = y_train == 0
        X_benign = X_train[benign_mask]
        logger.info(
            f"[Autoencoder] Training on {len(X_benign)} benign samples "
            f"(out of {len(X_train)} total)"
        )

        if self.model is None:
            self._build_model(X_benign.shape[1])

        X_t = torch.FloatTensor(X_benign).to(DEVICE)
        dataset = TensorDataset(X_t, X_t)  # Target is same as input (reconstruction)
        loader = DataLoader(dataset, batch_size=self.params["batch_size"], shuffle=True)

        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.params["learning_rate"])

        patience = self.params["early_stopping_patience"]
        best_loss = float("inf")
        patience_counter = 0
        best_state = None

        start = time.time()
        self.model.train()

        for epoch in range(self.params["epochs"]):
            epoch_loss = 0.0
            for batch_X, batch_target in loader:
                optimizer.zero_grad()
                output = self.model(batch_X)
                loss = criterion(output, batch_target)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(batch_X)

            avg_loss = epoch_loss / len(X_benign)
            self.train_losses.append(avg_loss)

            # Validation (on benign validation samples)
            if X_val is not None:
                val_benign_mask = y_val == 0
                if val_benign_mask.any():
                    val_errors = self._compute_reconstruction_error(X_val[val_benign_mask])
                    val_loss = np.mean(val_errors)
                    self.val_losses.append(val_loss)

                    if val_loss < best_loss:
                        best_loss = val_loss
                        patience_counter = 0
                        best_state = self.model.state_dict().copy()
                    else:
                        patience_counter += 1

                    if patience_counter >= patience:
                        logger.info(f"[Autoencoder] Early stopping at epoch {epoch + 1}")
                        break

            if (epoch + 1) % 10 == 0:
                logger.info(f"[Autoencoder] Epoch {epoch + 1}, Loss: {avg_loss:.6f}")

        if best_state is not None:
            self.model.load_state_dict(best_state)

        # Set detection threshold using validation data
        if X_val is not None:
            val_benign_errors = self._compute_reconstruction_error(X_val[y_val == 0])
            percentile = self.params["threshold_percentile"]
            self.threshold = np.percentile(val_benign_errors, percentile)
            logger.info(
                f"[Autoencoder] Threshold set at {percentile}th percentile: {self.threshold:.6f}"
            )
        else:
            # Fallback: use training data errors
            train_errors = self._compute_reconstruction_error(X_benign)
            self.threshold = np.percentile(train_errors, self.params["threshold_percentile"])

        self.training_time = time.time() - start
        self.is_fitted = True
        logger.info(f"[Autoencoder] Training completed in {self.training_time:.1f}s")
        return self

    def predict(self, X):
        """
        Predict: 0 = benign (low reconstruction error), 1 = attack (high error).
        """
        errors = self._compute_reconstruction_error(X)
        predictions = (errors > self.threshold).astype(int)
        return predictions

    def predict_proba(self, X):
        """
        Return pseudo-probabilities based on reconstruction error.
        Higher error -> higher probability of being an attack.

        We normalize errors using a sigmoid-like scaling so the output
        is bounded in [0, 1] and can be used for ROC-AUC computation.
        """
        errors = self._compute_reconstruction_error(X)
        # Sigmoid scaling centered on the threshold
        # This converts raw errors into [0, 1] range
        scale = self.threshold if self.threshold > 0 else 1.0
        attack_proba = 1.0 / (1.0 + np.exp(-(errors - self.threshold) / scale))
        benign_proba = 1.0 - attack_proba
        return np.column_stack([benign_proba, attack_proba])

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        filepath = os.path.join(path, f"{self.name}.pt")
        torch.save({
            "model_state": self.model.state_dict(),
            "input_dim": self.input_dim,
            "threshold": self.threshold,
            "params": self.params,
        }, filepath)
        logger.info(f"Model '{self.name}' saved to {filepath}")

    def load(self, path):
        filepath = os.path.join(path, f"{self.name}.pt")
        checkpoint = torch.load(filepath, map_location=DEVICE, weights_only=False)
        self.input_dim = checkpoint["input_dim"]
        self.threshold = checkpoint["threshold"]
        self.params = checkpoint["params"]
        self._build_model(self.input_dim)
        self.model.load_state_dict(checkpoint["model_state"])
        self.is_fitted = True
        logger.info(f"Model '{self.name}' loaded from {filepath}")
