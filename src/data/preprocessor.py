"""
Preprocessing Pipeline for Network Traffic Data
================================================
Handles cleaning, encoding, normalization, splitting, and class imbalance.
All transformations are fitted on training data only to prevent data leakage.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
import yaml
import os
import joblib
import logging

logger = logging.getLogger(__name__)


def load_config(config_path="config/config.yaml"):
    """Load the YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


class DataPreprocessor:
    """
    Preprocesses network traffic data for ML-based intrusion detection.

    The pipeline:
    1. Remove invalid values (NaN, Inf)
    2. Encode categorical features (Label Encoding)
    3. Split into train/val/test (stratified)
    4. Normalize numerical features (fit on train only)
    5. Optionally apply SMOTE to balance classes (train only)

    Important: The scaler and encoders are fitted ONLY on training data
    to prevent data leakage into validation/test sets.
    """

    def __init__(self, config=None):
        if config is None:
            config = load_config()
        self.config = config["preprocessing"]
        self.seed = config["random_seed"]

        # These are fitted during preprocessing and saved for inference
        self.scaler = None
        self.label_encoder = LabelEncoder()
        self.categorical_encoders = {}  # column_name -> LabelEncoder
        self.feature_columns = None     # List of feature column names after preprocessing

    def clean(self, df, label_column):
        """
        Step 1: Clean the dataframe.
        - Drop columns that are entirely NaN
        - Replace Inf/-Inf with NaN, then fill or drop
        - Remove duplicate rows
        - Strip whitespace from string columns
        """
        original_shape = df.shape
        logger.info(f"Cleaning data: {original_shape[0]} rows, {original_shape[1]} columns")

        # Strip whitespace from column names
        df.columns = df.columns.str.strip()

        # Strip whitespace from string/object columns (including labels)
        for col in df.select_dtypes(include=["object"]).columns:
            df[col] = df[col].str.strip()

        # Replace Inf values with NaN
        df.replace([np.inf, -np.inf], np.nan, inplace=True)

        # Drop columns with too many missing values
        max_missing = self.config["max_missing_ratio"]
        missing_ratio = df.isnull().mean()
        cols_to_drop = missing_ratio[missing_ratio > max_missing].index.tolist()
        if cols_to_drop:
            logger.info(f"Dropping columns with >{max_missing*100}% missing: {cols_to_drop}")
            df.drop(columns=cols_to_drop, inplace=True)

        # Drop rows with remaining NaN values
        rows_before = len(df)
        df.dropna(inplace=True)
        rows_dropped = rows_before - len(df)
        if rows_dropped > 0:
            logger.info(f"Dropped {rows_dropped} rows with NaN values ({rows_dropped/rows_before*100:.1f}%)")

        # Remove duplicates
        rows_before = len(df)
        df.drop_duplicates(inplace=True)
        dupes_dropped = rows_before - len(df)
        if dupes_dropped > 0:
            logger.info(f"Dropped {dupes_dropped} duplicate rows")

        logger.info(f"After cleaning: {df.shape[0]} rows, {df.shape[1]} columns")
        return df

    def encode_categoricals(self, df, label_column, fit=True):
        """
        Step 2: Encode categorical (non-numeric) features using LabelEncoding.
        The label column is handled separately.
        """
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

        # Don't encode the label column here — handle it separately
        if label_column in categorical_cols:
            categorical_cols.remove(label_column)

        for col in categorical_cols:
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.categorical_encoders[col] = le
                logger.info(f"Encoded '{col}': {len(le.classes_)} unique values")
            else:
                le = self.categorical_encoders[col]
                # Handle unseen categories at inference time
                df[col] = df[col].astype(str).map(
                    lambda x: le.transform([x])[0] if x in le.classes_ else -1
                )

        return df

    def encode_labels(self, labels, binary=True, fit=True):
        """
        Encode target labels.

        Parameters
        ----------
        labels : pd.Series
            Raw label values (e.g., "BENIGN", "DoS", "Probe")
        binary : bool
            If True, encode as 0 (benign) vs 1 (attack).
            If False, encode each attack type as a separate class.
        fit : bool
            Whether to fit the encoder (True for training, False for inference)

        Returns
        -------
        np.ndarray : Encoded labels
        """
        if binary:
            # Binary: 0 = benign, 1 = attack
            # The benign label is already identified in the dataset config
            # Here we just need the caller to pass already-binarized labels
            if fit:
                self.label_encoder.fit(labels)
            return self.label_encoder.transform(labels)
        else:
            if fit:
                self.label_encoder.fit(labels)
            return self.label_encoder.transform(labels)

    def split(self, X, y):
        """
        Step 3: Stratified train/validation/test split.

        Returns (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        test_size = self.config["test_size"]
        val_size = self.config["val_size"]

        # First split: train+val vs test
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.seed, stratify=y
        )

        # Second split: train vs val (val_size is fraction of original, so adjust)
        val_fraction = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val, test_size=val_fraction,
            random_state=self.seed, stratify=y_train_val
        )

        logger.info(
            f"Split sizes - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}"
        )
        return X_train, X_val, X_test, y_train, y_val, y_test

    def normalize(self, X_train, X_val=None, X_test=None, fit=True):
        """
        Step 4: Normalize numerical features.
        Scaler is fitted ONLY on training data to prevent data leakage.

        Returns normalized arrays in the same order as inputs.
        """
        scaler_type = self.config["scaler"]
        if fit:
            if scaler_type == "standard":
                self.scaler = StandardScaler()
            elif scaler_type == "minmax":
                self.scaler = MinMaxScaler()
            else:
                raise ValueError(f"Unknown scaler type: {scaler_type}")

            X_train = self.scaler.fit_transform(X_train)
            logger.info(f"Fitted {scaler_type} scaler on training data")
        else:
            X_train = self.scaler.transform(X_train)

        result = [X_train]
        if X_val is not None:
            result.append(self.scaler.transform(X_val))
        if X_test is not None:
            result.append(self.scaler.transform(X_test))

        return result if len(result) > 1 else result[0]

    def apply_smote(self, X_train, y_train):
        """
        Step 5: Apply SMOTE to balance the training set.
        Only applied to training data, NEVER to validation/test.
        """
        if not self.config["smote"]["enabled"]:
            logger.info("SMOTE disabled in config, skipping")
            return X_train, y_train

        logger.info(f"Class distribution before SMOTE: {np.bincount(y_train)}")

        smote = SMOTE(
            sampling_strategy=self.config["smote"]["sampling_strategy"],
            random_state=self.seed
        )
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

        logger.info(f"Class distribution after SMOTE: {np.bincount(y_resampled)}")
        logger.info(
            f"Training set size: {len(X_train)} -> {len(X_resampled)} "
            f"(+{len(X_resampled) - len(X_train)} synthetic samples)"
        )
        return X_resampled, y_resampled

    def preprocess(self, df, label_column, binary=True):
        """
        Run the full preprocessing pipeline.

        Parameters
        ----------
        df : pd.DataFrame
            Raw dataset with features and labels
        label_column : str
            Name of the column containing labels
        binary : bool
            If True, binary classification (benign vs attack)
            If False, multi-class (each attack type)

        Returns
        -------
        dict with keys:
            X_train, X_val, X_test : np.ndarray (normalized features)
            y_train, y_val, y_test : np.ndarray (encoded labels)
            feature_names : list of str
        """
        # Step 1: Clean
        df = self.clean(df, label_column)

        # Optionally subsample for faster experimentation
        max_samples = self.config.get("max_samples")
        if max_samples and len(df) > max_samples:
            df = df.sample(n=max_samples, random_state=self.seed)
            logger.info(f"Subsampled to {max_samples} rows")

        # Step 2: Encode categoricals
        df = self.encode_categoricals(df, label_column, fit=True)

        # Separate features and labels
        y_raw = df[label_column]
        X = df.drop(columns=[label_column])

        # Drop any remaining non-numeric columns that slipped through
        non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
        if non_numeric:
            logger.warning(f"Dropping non-numeric columns: {non_numeric}")
            X = X.select_dtypes(include=[np.number])

        self.feature_columns = X.columns.tolist()

        # Encode labels
        y = self.encode_labels(y_raw, binary=binary, fit=True)

        # Step 3: Split
        X_train, X_val, X_test, y_train, y_val, y_test = self.split(X.values, y)

        # Step 4: Normalize (fit on train only)
        X_train, X_val, X_test = self.normalize(X_train, X_val, X_test, fit=True)

        # Step 5: SMOTE on training data only
        X_train, y_train = self.apply_smote(X_train, y_train)

        return {
            "X_train": X_train,
            "X_val": X_val,
            "X_test": X_test,
            "y_train": y_train,
            "y_val": y_val,
            "y_test": y_test,
            "feature_names": self.feature_columns,
            "label_encoder": self.label_encoder,
        }

    def save(self, path):
        """Save fitted preprocessor (scaler, encoders) for later use."""
        os.makedirs(path, exist_ok=True)
        state = {
            "scaler": self.scaler,
            "label_encoder": self.label_encoder,
            "categorical_encoders": self.categorical_encoders,
            "feature_columns": self.feature_columns,
            "config": self.config,
        }
        filepath = os.path.join(path, "preprocessor.joblib")
        joblib.dump(state, filepath)
        logger.info(f"Preprocessor saved to {filepath}")

    def load(self, path):
        """Load a previously fitted preprocessor."""
        filepath = os.path.join(path, "preprocessor.joblib")
        state = joblib.load(filepath)
        self.scaler = state["scaler"]
        self.label_encoder = state["label_encoder"]
        self.categorical_encoders = state["categorical_encoders"]
        self.feature_columns = state["feature_columns"]
        self.config = state["config"]
        logger.info(f"Preprocessor loaded from {filepath}")
