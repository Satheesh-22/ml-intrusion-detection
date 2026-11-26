"""
MLP (Multi-Layer Perceptron) for Intrusion Detection
=====================================================
A simple feedforward neural network implemented in PyTorch.

How it works:
- Input layer receives the feature vector (e.g., 78 features for CICIDS2017)
- Hidden layers apply linear transformation + ReLU activation + dropout
- Output layer produces class probabilities via softmax

Why MLP and not something fancier (CNN, Transformer)?
- Network flow features are tabular (not spatial like images or sequential like text)
- MLPs are the natural fit for tabular data
- Simpler to train and explain than complex architectures
- Serves as the "deep learning baseline" to compare against tree-based models

Dropout (randomly zeroing neurons during training) prevents overfitting,
which is important because IDS datasets often have redundant features.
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

# Use GPU if available, otherwise CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MLPNetwork(nn.Module):
    """
    The actual PyTorch neural network architecture.

    Architecture example (with default config [128, 64, 32]):
        Input(78) -> Linear(128) -> ReLU -> Dropout
                  -> Linear(64)  -> ReLU -> Dropout
                  -> Linear(32)  -> ReLU -> Dropout
                  -> Linear(n_classes)
    """

    def __init__(self, input_dim, n_classes, hidden_layers, dropout):
        super().__init__()

        layers = []
        prev_dim = input_dim

        # Build hidden layers
        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        # Output layer (no activation — CrossEntropyLoss includes softmax)
        layers.append(nn.Linear(prev_dim, n_classes))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class MLPModel:
    """
    Wrapper around the MLP network with the same interface as traditional models:
    fit(), predict(), predict_proba(), save(), load().
    """

    def __init__(self, config, n_classes=2, input_dim=None):
        self.name = "mlp"
        self.config = config
        self.params = config["models"]["mlp"]
        self.n_classes = n_classes
        self.input_dim = input_dim
        self.model = None
        self.training_time = None
        self.is_fitted = False
        self.train_losses = []
        self.val_losses = []

    def _build_model(self, input_dim):
        """Create the neural network (deferred until we know input_dim)."""
        self.input_dim = input_dim
        self.model = MLPNetwork(
            input_dim=input_dim,
            n_classes=self.n_classes,
            hidden_layers=self.params["hidden_layers"],
            dropout=self.params["dropout"],
        ).to(DEVICE)

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """
        Train the MLP with early stopping.

        Early stopping monitors validation loss and stops training when it
        hasn't improved for `patience` epochs. This prevents overfitting:
        the model trains just long enough to learn patterns, not noise.
        """
        if self.model is None:
            self._build_model(X_train.shape[1])

        # Convert to PyTorch tensors
        X_train_t = torch.FloatTensor(X_train).to(DEVICE)
        y_train_t = torch.LongTensor(y_train).to(DEVICE)
        train_dataset = TensorDataset(X_train_t, y_train_t)
        train_loader = DataLoader(
            train_dataset, batch_size=self.params["batch_size"], shuffle=True
        )

        if X_val is not None:
            X_val_t = torch.FloatTensor(X_val).to(DEVICE)
            y_val_t = torch.LongTensor(y_val).to(DEVICE)

        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.params["learning_rate"])

        # Early stopping state
        patience = self.params["early_stopping_patience"]
        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None

        start = time.time()
        self.model.train()

        for epoch in range(self.params["epochs"]):
            # Training phase
            epoch_loss = 0.0
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(batch_X)

            avg_train_loss = epoch_loss / len(X_train)
            self.train_losses.append(avg_train_loss)

            # Validation phase
            if X_val is not None:
                self.model.eval()
                with torch.no_grad():
                    val_outputs = self.model(X_val_t)
                    val_loss = criterion(val_outputs, y_val_t).item()
                self.val_losses.append(val_loss)
                self.model.train()

                # Early stopping check
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state = self.model.state_dict().copy()
                else:
                    patience_counter += 1

                if patience_counter >= patience:
                    logger.info(
                        f"[MLP] Early stopping at epoch {epoch + 1} "
                        f"(val_loss: {val_loss:.4f}, best: {best_val_loss:.4f})"
                    )
                    break

            if (epoch + 1) % 10 == 0:
                msg = f"[MLP] Epoch {epoch + 1}/{self.params['epochs']}, Loss: {avg_train_loss:.4f}"
                if X_val is not None:
                    msg += f", Val Loss: {val_loss:.4f}"
                logger.info(msg)

        # Restore best model
        if best_state is not None:
            self.model.load_state_dict(best_state)

        self.training_time = time.time() - start
        self.is_fitted = True
        logger.info(f"[MLP] Training completed in {self.training_time:.1f}s")
        return self

    def predict(self, X):
        """Predict class labels."""
        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X).to(DEVICE)
            outputs = self.model(X_t)
            _, predicted = torch.max(outputs, 1)
        return predicted.cpu().numpy()

    def predict_proba(self, X):
        """Predict class probabilities (softmax output)."""
        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X).to(DEVICE)
            outputs = self.model(X_t)
            probabilities = torch.softmax(outputs, dim=1)
        return probabilities.cpu().numpy()

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        filepath = os.path.join(path, f"{self.name}.pt")
        torch.save({
            "model_state": self.model.state_dict(),
            "input_dim": self.input_dim,
            "n_classes": self.n_classes,
            "params": self.params,
        }, filepath)
        logger.info(f"Model '{self.name}' saved to {filepath}")

    def load(self, path):
        filepath = os.path.join(path, f"{self.name}.pt")
        checkpoint = torch.load(filepath, map_location=DEVICE, weights_only=False)
        self.input_dim = checkpoint["input_dim"]
        self.n_classes = checkpoint["n_classes"]
        self.params = checkpoint["params"]
        self._build_model(self.input_dim)
        self.model.load_state_dict(checkpoint["model_state"])
        self.is_fitted = True
        logger.info(f"Model '{self.name}' loaded from {filepath}")
