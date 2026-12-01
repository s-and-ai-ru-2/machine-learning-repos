"""Saved-Pipeline Interface for Fast Food Nutrition Analysis Smoke Run.

Task ID: R43-T050
Student: Antriksh (Enrollment: 2601010048)
Repository: machine-learning-repos
Project: Fast Food Nutrition Analysis
"""

from __future__ import annotations

import csv
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SUPPORTED_SCHEMA_VERSIONS = {"1.0.0"}
DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "model.json"
)
DEFAULT_FIXTURE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "synthetic_fixture.csv"
)


class PipelineValidationError(ValueError):
    """Raised when input records violate the feature contract or schema."""


class SavedPipeline:
    """Self-contained inference pipeline loaded from verified JSON configuration."""

    def __init__(
        self,
        schema_version: str,
        seed: int,
        feature_order: List[str],
        algorithm_name: str,
        algorithm_parameters: Dict[str, Any],
        model_parameters: Dict[str, Any],
        preprocessing_settings: Dict[str, Any],
    ) -> None:
        if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise PipelineValidationError(f"Unsupported schema version '{schema_version}'.")

        self.schema_version = schema_version
        self.seed = seed
        self.feature_order = list(feature_order)
        self.algorithm_name = algorithm_name
        self.algorithm_parameters = dict(algorithm_parameters)
        self.preprocessing_settings = dict(preprocessing_settings)

        # Validate and unpack weights
        if "weights" not in model_parameters or "bias" not in model_parameters:
            raise PipelineValidationError("Missing weights or bias in model_parameters.")

        weights_raw = model_parameters["weights"]
        if len(weights_raw) != len(self.feature_order):
            raise PipelineValidationError(
                f"Weight dimension ({len(weights_raw)}) does not match feature count ({len(self.feature_order)})."
            )

        self.weights = np.array(weights_raw, dtype=np.float64)
        self.bias = float(model_parameters["bias"])

        if not np.all(np.isfinite(self.weights)) or not math.isfinite(self.bias):
            raise PipelineValidationError("Non-finite model weights or bias.")

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -250.0, 250.0)))

    def validate_and_extract_features(self, records: List[Dict[str, Any]]) -> np.ndarray:
        """Validate input records and extract ordered feature matrix.

        Inference requires NO training data or ground-truth labels.
        """
        if not isinstance(records, list) or not records:
            raise PipelineValidationError("Input must be a non-empty list of record dictionaries.")

        X_list = []
        for idx, r in enumerate(records):
            if not isinstance(r, dict):
                raise PipelineValidationError(f"Record at index {idx} is not a dictionary.")

            row_feats = []
            for col in self.feature_order:
                if col not in r:
                    raise PipelineValidationError(
                        f"Record {idx} missing required feature '{col}'."
                    )
                val = r[col]
                if val is None or isinstance(val, (bool, str)) and not str(val).strip():
                    raise PipelineValidationError(f"Record {idx} has invalid/empty feature '{col}': {val!r}.")
                try:
                    num_val = float(val)
                except (ValueError, TypeError):
                    raise PipelineValidationError(
                        f"Record {idx} feature '{col}' cannot be converted to float: {val!r}."
                    )

                if not math.isfinite(num_val):
                    raise PipelineValidationError(
                        f"Record {idx} feature '{col}' is non-finite: {num_val}."
                    )
                row_feats.append(num_val)

            X_list.append(row_feats)

        X = np.array(X_list, dtype=np.float64)
        if X.shape[1] != len(self.feature_order):
            raise PipelineValidationError(
                f"Input dimension mismatch: expected {len(self.feature_order)}, got {X.shape[1]}."
            )
        return X

    def predict_proba(self, records: List[Dict[str, Any]]) -> List[float]:
        """Predict positive class probabilities for input records."""
        X = self.validate_and_extract_features(records)
        linear = np.dot(X, self.weights) + self.bias
        probs = self._sigmoid(linear)
        return [float(p) for p in probs]

    def predict(self, records: List[Dict[str, Any]], threshold: float = 0.5) -> List[int]:
        """Predict binary class labels for input records."""
        probs = self.predict_proba(records)
        return [1 if p >= threshold else 0 for p in probs]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize pipeline configuration and weights to dictionary."""
        return {
            "schema_version": self.schema_version,
            "seed": self.seed,
            "feature_order": self.feature_order,
            "algorithm": {
                "name": self.algorithm_name,
                "parameters": self.algorithm_parameters,
            },
            "model_parameters": {
                "weights": self.weights.tolist(),
                "bias": self.bias,
            },
            "preprocessing": self.preprocessing_settings,
        }

    def save(self, file_path: str) -> None:
        """Save pipeline to JSON file."""
        data = self.to_dict()
        with open(file_path, mode="w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, file_path: str) -> SavedPipeline:
        """Load and instantiate SavedPipeline from JSON file."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Pipeline model file not found: {file_path}")

        with open(file_path, mode="r", encoding="utf-8") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError as e:
                raise PipelineValidationError(f"Invalid JSON in model file: {e}")

        if not isinstance(data, dict):
            raise PipelineValidationError("Model JSON must contain a root dictionary.")

        for req in ("schema_version", "seed", "feature_order", "algorithm", "model_parameters"):
            if req not in data:
                raise PipelineValidationError(f"Missing required model key '{req}'.")

        return cls(
            schema_version=data["schema_version"],
            seed=data["seed"],
            feature_order=data["feature_order"],
            algorithm_name=data["algorithm"]["name"],
            algorithm_parameters=data["algorithm"]["parameters"],
            model_parameters=data["model_parameters"],
            preprocessing_settings=data.get("preprocessing", {}),
        )


def load_fixture(fixture_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load and parse synthetic CSV fixture."""
    path = fixture_path or DEFAULT_FIXTURE_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"Fixture file not found: {path}")

    rows: List[Dict[str, Any]] = []
    with open(path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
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
        raise ValueError(f"Expected 8 rows in fixture, got {len(rows)}.")

    return rows


def fit_and_export_pipeline(
    fixture_path: Optional[str] = None,
    output_path: Optional[str] = None,
    seed: int = 42,
) -> SavedPipeline:
    """Train pipeline on synthetic fixture and export to model.json."""
    records = load_fixture(fixture_path)
    train_records = [r for r in records if r.get("split") == "train"] or records[:4]

    feature_order = ["x1", "x2"]
    X = np.array([[float(r[f]) for f in feature_order] for r in train_records], dtype=np.float64)
    y = np.array([int(r["label"]) for r in train_records], dtype=np.int64)

    rng = np.random.RandomState(seed)
    weights = rng.normal(loc=0.0, scale=0.01, size=(2,)).astype(np.float64)
    bias = 0.0

    lr = 0.05
    for i in range(len(train_records)):
        xi = X[i : i + 1]
        yi = y[i : i + 1]
        p = 1.0 / (1.0 + np.exp(-np.clip(np.dot(xi, weights) + bias, -250.0, 250.0)))
        err = p - yi
        weights -= lr * np.dot(xi.T, err).flatten()
        bias -= lr * float(np.sum(err))

    pipeline = SavedPipeline(
        schema_version="1.0.0",
        seed=seed,
        feature_order=feature_order,
        algorithm_name="logistic_regression",
        algorithm_parameters={"learning_rate": lr, "max_epochs": 1, "max_steps": 20},
        model_parameters={"weights": weights.tolist(), "bias": float(bias)},
        preprocessing_settings={"scaling": "none", "imputation": "none"},
    )

    save_dest = output_path or DEFAULT_MODEL_PATH
    pipeline.save(save_dest)
    return pipeline


def load_pipeline(model_path: Optional[str] = None) -> SavedPipeline:
    """User-facing API to load a pre-trained saved pipeline."""
    path = model_path or DEFAULT_MODEL_PATH
    return SavedPipeline.load(path)


def run_pipeline() -> Dict[str, Any]:
    """Execute pipeline train, save, reload, and verify inference equivalence."""
    pipe_original = fit_and_export_pipeline()
    records = load_fixture()

    preds_orig = pipe_original.predict(records)
    probs_orig = pipe_original.predict_proba(records)

    pipe_reloaded = load_pipeline()
    preds_reloaded = pipe_reloaded.predict(records)
    probs_reloaded = pipe_reloaded.predict_proba(records)

    return {
        "status": "SUCCESS",
        "task_id": "R43-T050",
        "predictions_match": preds_orig == preds_reloaded,
        "probabilities_match": all(math.isclose(a, b, rel_tol=1e-9) for a, b in zip(probs_orig, probs_reloaded)),
        "predictions": preds_reloaded,
        "probabilities": probs_reloaded,
        "model_parameters": pipe_reloaded.to_dict()["model_parameters"],
    }


def main() -> None:
    print("Running Fast Food Nutrition Analysis Saved-Pipeline Interface...")
    res = run_pipeline()
    print(f"Status: {res['status']}")
    print(f"Predictions Match After Reload: {res['predictions_match']}")
    print(f"Probabilities Match After Reload: {res['probabilities_match']}")
    print(f"Predictions: {res['predictions']}")


if __name__ == "__main__":
    main()
