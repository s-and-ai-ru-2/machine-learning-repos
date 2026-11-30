"""Bounded CPU Smoke Run Pipeline for ParkingSpaceDetector Verification.

Task ID: R43-T046
Student: Antriksh (Enrollment: 2601010048)
Repository: machine-learning-repos
Project: ParkingSpaceDetector

This module provides a tiny, reproducible, CPU-only classification pipeline
designed strictly for smoke testing and automated CI verification.
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

DEFAULT_RANDOM_SEED: int = 42
MAX_ALLOWED_SAMPLES: int = 32
MAX_ALLOWED_EPOCHS: int = 1
MAX_ALLOWED_STEPS: int = 20

REQUIRED_SCHEMA: List[str] = ["record_id", "group_id", "x1", "x2", "label"]
DEFAULT_FIXTURE_PATH: str = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "synthetic_fixture.csv"
)


def load_fixture(fixture_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load and parse the synthetic CSV fixture.

    Args:
        fixture_path: Optional path to the CSV fixture file.

    Returns:
        List of row dictionaries containing typed values.

    Raises:
        FileNotFoundError: If the fixture file does not exist.
        ValueError: If file cannot be read or parsed.
    """
    path = fixture_path or DEFAULT_FIXTURE_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"Fixture file not found at path: {path}")

    rows: List[Dict[str, Any]] = []
    with open(path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty or invalid CSV file: {path}")

        for row_idx, raw_row in enumerate(reader):
            clean_row: Dict[str, Any] = {}
            for k, v in raw_row.items():
                if k is None or v is None:
                    continue
                k_clean = k.strip()
                v_clean = v.strip()
                if k_clean in ("x1", "x2"):
                    clean_row[k_clean] = float(v_clean)
                elif k_clean == "label":
                    clean_row[k_clean] = int(v_clean)
                else:
                    clean_row[k_clean] = v_clean
            rows.append(clean_row)

    return rows


def validate_fixture(rows: List[Dict[str, Any]]) -> None:
    """Validate that the dataset satisfies all schema and integrity constraints.

    Args:
        rows: List of record dictionaries.

    Raises:
        ValueError: If rows violate schema, size, or data constraints.
    """
    if not rows:
        raise ValueError("Fixture contains no records.")

    if len(rows) > MAX_ALLOWED_SAMPLES:
        raise ValueError(
            f"Fixture size {len(rows)} exceeds maximum allowed samples ({MAX_ALLOWED_SAMPLES})."
        )

    if len(rows) != 8:
        raise ValueError(
            f"Expected exactly 8 synthetic fixture rows, but found {len(rows)}."
        )

    record_ids = set()
    for idx, r in enumerate(rows):
        for col in REQUIRED_SCHEMA:
            if col not in r:
                raise ValueError(
                    f"Row {idx} missing required schema column: '{col}'."
                )

        # Validate record_id uniqueness
        rec_id = r["record_id"]
        if not rec_id or rec_id in record_ids:
            raise ValueError(f"Duplicate or empty record_id detected: '{rec_id}'.")
        record_ids.add(rec_id)

        # Validate numerical features and labels
        x1, x2, label = r["x1"], r["x2"], r["label"]
        if not math.isfinite(x1) or not math.isfinite(x2):
            raise ValueError(f"Non-finite feature value in row {idx}: x1={x1}, x2={x2}.")

        if label not in (0, 1):
            raise ValueError(
                f"Binary classification label must be 0 or 1, got {label} in row {idx}."
            )


def split_data(
    rows: List[Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Partition records into train, validation, and test splits.

    Ensures zero leakage across partitions (both record_id and group_id).

    Args:
        rows: List of validated records.

    Returns:
        Tuple of (train_rows, val_rows, test_rows).

    Raises:
        ValueError: If partition leakage is detected or splits are empty.
    """
    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []

    for r in rows:
        split_name = r.get("split", "").lower()
        if split_name == "train":
            train_rows.append(r)
        elif split_name == "val":
            val_rows.append(r)
        elif split_name == "test":
            test_rows.append(r)
        else:
            raise ValueError(f"Unknown or missing split partition '{split_name}'.")

    if not train_rows or not val_rows or not test_rows:
        raise ValueError(
            f"All splits must be non-empty. Counts: train={len(train_rows)}, "
            f"val={len(val_rows)}, test={len(test_rows)}"
        )

    # Check for partition leakage
    train_rec = {r["record_id"] for r in train_rows}
    val_rec = {r["record_id"] for r in val_rows}
    test_rec = {r["record_id"] for r in test_rows}

    if train_rec.intersection(val_rec) or train_rec.intersection(test_rec) or val_rec.intersection(test_rec):
        raise ValueError("Data leakage detected: overlapping record_ids across partitions.")

    train_grp = {r["group_id"] for r in train_rows}
    val_grp = {r["group_id"] for r in val_rows}
    test_grp = {r["group_id"] for r in test_rows}

    if train_grp.intersection(val_grp) or train_grp.intersection(test_grp) or val_grp.intersection(test_grp):
        raise ValueError("Group leakage detected: overlapping group_ids across partitions.")

    return train_rows, val_rows, test_rows


def extract_features_and_labels(
    records: List[Dict[str, Any]]
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert record dicts into NumPy arrays (X, y).

    Args:
        records: List of record dictionaries.

    Returns:
        Tuple of (X, y) where X is shape (N, 2) and y is shape (N,).
    """
    features = np.array([[float(r["x1"]), float(r["x2"])] for r in records], dtype=np.float64)
    labels = np.array([int(r["label"]) for r in records], dtype=np.int64)
    return features, labels


class TinyLogisticRegression:
    """CPU-only, deterministic logistic regression classifier.

    Designed for lightweight pipeline verification with bounded training steps.
    """

    def __init__(self, random_seed: int = DEFAULT_RANDOM_SEED) -> None:
        self.random_seed = random_seed
        self.rng = np.random.RandomState(random_seed)
        self.weights: Optional[np.ndarray] = None
        self.bias: float = 0.0
        self.training_steps: int = 0
        self.loss_history: List[float] = []

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        """Numerically stable sigmoid function."""
        z_clipped = np.clip(z, -250.0, 250.0)
        return 1.0 / (1.0 + np.exp(-z_clipped))

    @staticmethod
    def compute_bce_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
        """Compute binary cross-entropy loss."""
        eps = 1e-15
        p = np.clip(y_prob, eps, 1.0 - eps)
        loss = -np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p))
        return float(loss)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        learning_rate: float = 0.05,
        max_epochs: int = MAX_ALLOWED_EPOCHS,
        max_steps: int = MAX_ALLOWED_STEPS,
    ) -> TinyLogisticRegression:
        """Train the classifier using mini-batch / sample stochastic gradient descent.

        Enforces strict limits: max_epochs <= 1 and total_steps <= 20.

        Args:
            X: Input features array of shape (N, D).
            y: Binary target labels array of shape (N,).
            learning_rate: Gradient descent step size.
            max_epochs: Upper bound on training epochs (max 1).
            max_steps: Upper bound on gradient update steps (max 20).

        Returns:
            self.
        """
        if max_epochs > MAX_ALLOWED_EPOCHS:
            raise ValueError(
                f"Epoch budget {max_epochs} exceeds limit of {MAX_ALLOWED_EPOCHS}."
            )
        if max_steps > MAX_ALLOWED_STEPS:
            raise ValueError(
                f"Step budget {max_steps} exceeds limit of {MAX_ALLOWED_STEPS}."
            )

        n_samples, n_features = X.shape

        # Deterministic weight initialization
        self.weights = self.rng.normal(loc=0.0, scale=0.01, size=(n_features,)).astype(np.float64)
        self.bias = 0.0
        self.training_steps = 0
        self.loss_history.clear()

        for _ in range(max_epochs):
            for i in range(n_samples):
                if self.training_steps >= max_steps:
                    break

                xi = X[i : i + 1]  # Shape: (1, n_features)
                yi = y[i : i + 1]  # Shape: (1,)

                # Forward pass
                linear_output = np.dot(xi, self.weights) + self.bias
                y_pred_prob = self._sigmoid(linear_output)

                # Gradient computation for BCE loss
                error = y_pred_prob - yi  # Shape: (1,)
                grad_w = np.dot(xi.T, error).flatten()  # Shape: (n_features,)
                grad_b = float(np.sum(error))

                # Parameter update
                self.weights -= learning_rate * grad_w
                self.bias -= learning_rate * grad_b

                self.training_steps += 1

                step_loss = self.compute_bce_loss(yi, y_pred_prob)
                self.loss_history.append(step_loss)

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict positive class probabilities for input features.

        Args:
            X: Input features of shape (N, D).

        Returns:
            Array of probabilities of shape (N,).
        """
        if self.weights is None:
            raise RuntimeError("Model has not been fitted yet.")
        linear_output = np.dot(X, self.weights) + self.bias
        return self._sigmoid(linear_output).flatten()

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict binary class labels for input features.

        Args:
            X: Input features of shape (N, D).
            threshold: Probability decision threshold.

        Returns:
            Integer array of predicted labels (0 or 1) of shape (N,).
        """
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(np.int64)


def run_pipeline(
    fixture_path: Optional[str] = None,
    seed: int = DEFAULT_RANDOM_SEED,
    max_epochs: int = MAX_ALLOWED_EPOCHS,
    max_steps: int = MAX_ALLOWED_STEPS,
) -> Dict[str, Any]:
    """Execute the bounded CPU smoke run pipeline.

    Args:
        fixture_path: Optional custom fixture file path.
        seed: Random seed for deterministic reproducibility.
        max_epochs: Maximum training epochs (<= 1).
        max_steps: Maximum gradient update steps (<= 20).

    Returns:
        Structured dictionary containing pipeline verification results.
    """
    # 1. Load and validate data fixture
    rows = load_fixture(fixture_path)
    validate_fixture(rows)

    # 2. Split partitions and extract arrays
    train_rows, val_rows, test_rows = split_data(rows)
    X_train, y_train = extract_features_and_labels(train_rows)
    X_val, y_val = extract_features_and_labels(val_rows)
    X_test, y_test = extract_features_and_labels(test_rows)

    # 3. Initialize and train model
    model = TinyLogisticRegression(random_seed=seed)
    model.fit(X_train, y_train, max_epochs=max_epochs, max_steps=max_steps)

    # 4. Generate predictions
    train_probs = model.predict_proba(X_train)
    train_preds = model.predict(X_train)
    val_probs = model.predict_proba(X_val)
    val_preds = model.predict(X_val)
    test_probs = model.predict_proba(X_test)
    test_preds = model.predict(X_test)

    # 5. Compute losses
    train_loss = TinyLogisticRegression.compute_bce_loss(y_train, train_probs)
    val_loss = TinyLogisticRegression.compute_bce_loss(y_val, val_probs)
    test_loss = TinyLogisticRegression.compute_bce_loss(y_test, test_probs)

    # 6. Validate shapes
    if train_preds.shape != (len(train_rows),):
        raise ValueError(f"Train prediction shape mismatch: {train_preds.shape}")
    if val_preds.shape != (len(val_rows),):
        raise ValueError(f"Val prediction shape mismatch: {val_preds.shape}")
    if test_preds.shape != (len(test_rows),):
        raise ValueError(f"Test prediction shape mismatch: {test_preds.shape}")

    # 7. Validate finite outputs
    for name, arr in [
        ("train_probs", train_probs),
        ("val_probs", val_probs),
        ("test_probs", test_probs),
        ("weights", model.weights),
    ]:
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values detected in {name}.")

    for name, val in [("train_loss", train_loss), ("val_loss", val_loss), ("test_loss", test_loss)]:
        if not math.isfinite(val):
            raise ValueError(f"Non-finite loss value detected in {name}: {val}")

    results: Dict[str, Any] = {
        "status": "SUCCESS",
        "task_id": "R43-T046",
        "seed": seed,
        "sample_count": len(rows),
        "split_counts": {
            "train": len(train_rows),
            "val": len(val_rows),
            "test": len(test_rows),
        },
        "training_steps_recorded": model.training_steps,
        "step_loss_history": model.loss_history,
        "metrics": {
            "train_loss": train_loss,
            "val_loss": val_loss,
            "test_loss": test_loss,
            "train_accuracy": float(np.mean(train_preds == y_train)),
            "val_accuracy": float(np.mean(val_preds == y_val)),
            "test_accuracy": float(np.mean(test_preds == y_test)),
        },
        "model_parameters": {
            "weights": model.weights.tolist() if model.weights is not None else [],
            "bias": float(model.bias),
        },
        "predictions": {
            "train_pred_labels": train_preds.tolist(),
            "train_pred_probs": train_probs.tolist(),
            "val_pred_labels": val_preds.tolist(),
            "val_pred_probs": val_probs.tolist(),
            "test_pred_labels": test_preds.tolist(),
            "test_pred_probs": test_probs.tolist(),
        },
        "limits": {
            "max_samples": MAX_ALLOWED_SAMPLES,
            "max_epochs": MAX_ALLOWED_EPOCHS,
            "max_steps": MAX_ALLOWED_STEPS,
            "cpu_only": True,
        },
    }

    return results


def main() -> None:
    """CLI entrypoint for executing pipeline."""
    print("Executing bounded CPU smoke run pipeline...")
    res = run_pipeline()
    print(f"Status: {res['status']}")
    print(f"Samples processed: {res['sample_count']}")
    print(f"Training steps executed: {res['training_steps_recorded']}")
    print(f"Train loss: {res['metrics']['train_loss']:.4f}")
    print(f"Val loss:   {res['metrics']['val_loss']:.4f}")
    print(f"Test loss:  {res['metrics']['test_loss']:.4f}")
    print(f"Weights:    {res['model_parameters']['weights']}")
    print(f"Bias:       {res['model_parameters']['bias']:.4f}")
    print(f"Test predictions: {res['predictions']['test_pred_labels']}")


if __name__ == "__main__":
    main()
