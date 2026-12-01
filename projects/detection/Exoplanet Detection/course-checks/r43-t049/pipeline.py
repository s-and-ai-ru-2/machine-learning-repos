"""Input Perturbation and Order Invariance Robustness Pipeline for Exoplanet Detection.

Task ID: R43-T049
Student: Antriksh (Enrollment: 2601010048)
Repository: machine-learning-repos
Project: Exoplanet Detection
"""

from __future__ import annotations

import csv
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

DEFAULT_RANDOM_SEED: int = 42
DEFAULT_FIXTURE_PATH: str = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "synthetic_fixture.csv"
)

REQUIRED_RECORD_SCHEMA: List[str] = ["record_id", "group_id", "x1", "x2", "label"]


class RobustnessError(ValueError):
    """Raised when unsupported input records are supplied to the interface."""


def load_fixture(fixture_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load and parse synthetic CSV fixture."""
    path = fixture_path or DEFAULT_FIXTURE_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"Fixture file not found: {path}")

    rows: List[Dict[str, Any]] = []
    with open(path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV file: {path}")

        for r in reader:
            clean: Dict[str, Any] = {}
            for k, v in r.items():
                if k is None or v is None:
                    continue
                k_clean = k.strip()
                v_clean = v.strip()
                if k_clean in ("x1", "x2"):
                    clean[k_clean] = float(v_clean)
                elif k_clean == "label":
                    clean[k_clean] = int(v_clean)
                else:
                    clean[k_clean] = v_clean
            rows.append(clean)

    if len(rows) != 8:
        raise ValueError(f"Expected exactly 8 rows in fixture, got {len(rows)}.")

    return rows


def validate_records(records: List[Dict[str, Any]]) -> None:
    """Validate input records for robustness and schema integrity.

    Raises:
        RobustnessError: If records are malformed, missing required fields,
            contain duplicates, or feature values are non-finite.
    """
    if not isinstance(records, list) or not records:
        raise RobustnessError("Input must be a non-empty list of records.")

    seen_ids = set()
    for idx, r in enumerate(records):
        if not isinstance(r, dict):
            raise RobustnessError(f"Record at index {idx} is not a dictionary.")

        for col in ("record_id", "x1", "x2"):
            if col not in r:
                raise RobustnessError(f"Record {idx} missing required field '{col}'.")

        rid = str(r["record_id"]).strip()
        if not rid:
            raise RobustnessError(f"Record {idx} contains empty record_id.")
        if rid in seen_ids:
            raise RobustnessError(f"Duplicate record_id detected: '{rid}'.")
        seen_ids.add(rid)

        try:
            x1 = float(r["x1"])
            x2 = float(r["x2"])
        except (ValueError, TypeError):
            raise RobustnessError(f"Record {idx} features must be numeric.")

        if not math.isfinite(x1) or not math.isfinite(x2):
            raise RobustnessError(f"Record {idx} contains non-finite feature values (x1={x1}, x2={x2}).")


class TinyLogisticRegression:
    """CPU-only linear model with deterministic initialization."""

    def __init__(self, seed: int = DEFAULT_RANDOM_SEED) -> None:
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self.weights: Optional[np.ndarray] = None
        self.bias: float = 0.0

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -250.0, 250.0)))

    def fit(self, X: np.ndarray, y: np.ndarray, lr: float = 0.05, steps: int = 4) -> TinyLogisticRegression:
        n_samples, n_features = X.shape
        self.weights = self.rng.normal(loc=0.0, scale=0.01, size=(n_features,)).astype(np.float64)
        self.bias = 0.0

        for i in range(min(steps, n_samples)):
            xi = X[i : i + 1]
            yi = y[i : i + 1]
            p = self._sigmoid(np.dot(xi, self.weights) + self.bias)
            err = p - yi
            self.weights -= lr * np.dot(xi.T, err).flatten()
            self.bias -= lr * float(np.sum(err))

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Model is not fitted.")
        return self._sigmoid(np.dot(X, self.weights) + self.bias).flatten()

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int64)


def predict_by_record_id(
    records: List[Dict[str, Any]], model: TinyLogisticRegression
) -> Dict[str, Dict[str, Any]]:
    """Generate predictions aligned and keyed by stable record_id.

    Args:
        records: Validated list of observation records.
        model: Fitted classification model.

    Returns:
        Mapping from record_id to dict with label and probability.
    """
    validate_records(records)
    X = np.array([[float(r["x1"]), float(r["x2"])] for r in records], dtype=np.float64)
    probs = model.predict_proba(X)
    labels = model.predict(X)

    output: Dict[str, Dict[str, Any]] = {}
    for idx, r in enumerate(records):
        rid = r["record_id"]
        output[rid] = {
            "predicted_label": int(labels[idx]),
            "predicted_proba": float(probs[idx]),
        }
    return output


def test_order_invariance(
    records: List[Dict[str, Any]],
    model: TinyLogisticRegression,
    permutation_seed: int = 999,
) -> Dict[str, Any]:
    """Verify classification predictions are invariant to record input ordering.

    Args:
        records: Validated list of input records.
        model: Fitted classification model.
        permutation_seed: Seed for deterministic row shuffling.

    Returns:
        Structured test result dictionary.
    """
    validate_records(records)

    # 1. Prediction on original order
    preds_orig = predict_by_record_id(records, model)

    # 2. Deterministic permutation
    rng = np.random.RandomState(permutation_seed)
    shuffled_indices = rng.permutation(len(records))
    reordered_records = [records[i] for i in shuffled_indices]

    # 3. Prediction on reordered input
    preds_reordered = predict_by_record_id(reordered_records, model)

    # 4. Align by record_id and compare
    mismatches = []
    for rid, orig_out in preds_orig.items():
        if rid not in preds_reordered:
            mismatches.append({"record_id": rid, "error": "Missing from reordered predictions"})
            continue
        reord_out = preds_reordered[rid]
        if orig_out["predicted_label"] != reord_out["predicted_label"]:
            mismatches.append({
                "record_id": rid,
                "original_label": orig_out["predicted_label"],
                "reordered_label": reord_out["predicted_label"],
            })
        if not math.isclose(orig_out["predicted_proba"], reord_out["predicted_proba"], rel_tol=1e-9):
            mismatches.append({
                "record_id": rid,
                "original_prob": orig_out["predicted_proba"],
                "reordered_prob": reord_out["predicted_proba"],
            })

    is_invariant = len(mismatches) == 0

    return {
        "status": "PASS" if is_invariant else "FAIL",
        "sample_count": len(records),
        "is_invariant": is_invariant,
        "mismatches": mismatches,
        "original_order": [r["record_id"] for r in records],
        "permuted_order": [r["record_id"] for r in reordered_records],
        "predictions_by_id": preds_orig,
    }


def run_pipeline(
    fixture_path: Optional[str] = None,
    seed: int = DEFAULT_RANDOM_SEED,
    permutation_seed: int = 999,
) -> Dict[str, Any]:
    """Execute robustness pipeline smoke run."""
    records = load_fixture(fixture_path)
    validate_records(records)

    train_records = [r for r in records if r.get("split") == "train"] or records[:4]
    X_train = np.array([[float(r["x1"]), float(r["x2"])] for r in train_records], dtype=np.float64)
    y_train = np.array([int(r["label"]) for r in train_records], dtype=np.int64)

    model = TinyLogisticRegression(seed=seed)
    model.fit(X_train, y_train, lr=0.05, steps=4)

    invariance_result = test_order_invariance(records, model, permutation_seed=permutation_seed)

    return {
        "status": "SUCCESS",
        "task_id": "R43-T049",
        "seed": seed,
        "invariance_check": invariance_result,
    }


def main() -> None:
    print("Running Exoplanet Detection Robustness Smoke Pipeline...")
    res = run_pipeline()
    print(f"Status: {res['status']}")
    print(f"Invariance: {res['invariance_check']['is_invariant']}")
    print(f"Original Order: {res['invariance_check']['original_order']}")
    print(f"Permuted Order: {res['invariance_check']['permuted_order']}")


if __name__ == "__main__":
    main()
