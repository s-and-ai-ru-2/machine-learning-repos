"""Reproducible Configuration System for Classification Pipeline.

Task ID: R43-T047
Student: Antriksh (Enrollment: 2601010048)
Repository: machine-learning-repos
Project: Retail Price Prediction

This module implements a serializable, validated configuration specification
and a reproducible classification pipeline for smoke testing and automated CI.
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

SUPPORTED_SCHEMA_VERSIONS: Set[str] = {"1.0.0"}
ALLOWED_TOP_LEVEL_KEYS: Set[str] = {
    "schema_version",
    "seed",
    "feature_order",
    "target_column",
    "split_ids",
    "algorithm",
    "preprocessing",
    "environment",
}
ALLOWED_SPLIT_KEYS: Set[str] = {"train", "validation", "test"}
ALLOWED_ALGORITHM_KEYS: Set[str] = {"name", "parameters"}
ALLOWED_ALGORITHM_PARAMS: Set[str] = {"learning_rate", "max_epochs", "max_steps"}
ALLOWED_PREPROCESSING_KEYS: Set[str] = {"scaling", "imputation"}
ALLOWED_ENVIRONMENT_KEYS: Set[str] = {"python_version", "dependencies"}

REQUIRED_FIXTURE_SCHEMA: List[str] = ["record_id", "group_id", "x1", "x2", "label"]

DEFAULT_FIXTURE_PATH: str = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "synthetic_fixture.csv"
)
DEFAULT_CONFIG_PATH: str = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "config.json"
)


class ConfigurationError(ValueError):
    """Raised when configuration validation encounters invalid or contradictory settings."""


@dataclass(frozen=True)
class SplitIDs:
    """Explicit train, validation, and test record ID assignments."""

    train: Tuple[str, ...]
    validation: Tuple[str, ...]
    test: Tuple[str, ...]


@dataclass(frozen=True)
class AlgorithmSettings:
    """Algorithm hyperparameters and bounds."""

    name: str
    learning_rate: float
    max_epochs: int
    max_steps: int


@dataclass(frozen=True)
class PreprocessingSettings:
    """Data preprocessing and feature scaling settings."""

    scaling: str
    imputation: str


@dataclass(frozen=True)
class EnvironmentSettings:
    """Execution environment details for auditing and reproducibility."""

    python_version: str
    dependencies: Dict[str, str]


@dataclass(frozen=True)
class PipelineConfig:
    """Immutable, fully-validated pipeline configuration."""

    schema_version: str
    seed: int
    feature_order: Tuple[str, ...]
    target_column: str
    split_ids: SplitIDs
    algorithm: AlgorithmSettings
    preprocessing: PreprocessingSettings
    environment: EnvironmentSettings


def _reject_unknown_keys(data: Dict[str, Any], allowed_keys: Set[str], context: str) -> None:
    """Validate that dictionary contains no unknown or unsupported fields."""
    unknown = set(data.keys()) - allowed_keys
    if unknown:
        raise ConfigurationError(
            f"Unknown field(s) in {context}: {sorted(list(unknown))}. "
            f"Allowed fields are: {sorted(list(allowed_keys))}."
        )


def config_from_dict(raw: Dict[str, Any]) -> PipelineConfig:
    """Parse and strictly validate a dictionary into a PipelineConfig object.

    Args:
        raw: Dictionary containing raw configuration data.

    Returns:
        Validated PipelineConfig object.

    Raises:
        ConfigurationError: On schema violation, unknown fields, or invalid settings.
    """
    if not isinstance(raw, dict):
        raise ConfigurationError(f"Configuration must be a JSON object, got {type(raw).__name__}.")

    # 1. Reject unknown top-level keys
    _reject_unknown_keys(raw, ALLOWED_TOP_LEVEL_KEYS, "configuration root")

    # 2. Check required top-level keys
    missing_top = ALLOWED_TOP_LEVEL_KEYS - set(raw.keys())
    if missing_top:
        raise ConfigurationError(f"Missing required configuration key(s): {sorted(list(missing_top))}.")

    # 3. Validate schema_version
    schema_version = str(raw["schema_version"]).strip()
    if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ConfigurationError(
            f"Unsupported schema_version '{schema_version}'. Supported versions: {sorted(list(SUPPORTED_SCHEMA_VERSIONS))}."
        )

    # 4. Validate seed
    seed = raw["seed"]
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ConfigurationError(f"Seed must be a non-negative integer, got {seed!r}.")

    # 5. Validate feature_order
    feature_order_raw = raw["feature_order"]
    if not isinstance(feature_order_raw, (list, tuple)) or not feature_order_raw:
        raise ConfigurationError("feature_order must be a non-empty list of strings.")
    for f in feature_order_raw:
        if not isinstance(f, str) or not f.strip():
            raise ConfigurationError(f"Invalid feature name '{f}' in feature_order.")
    if len(feature_order_raw) != len(set(feature_order_raw)):
        raise ConfigurationError(f"Duplicate features detected in feature_order: {feature_order_raw}.")
    feature_order = tuple(f.strip() for f in feature_order_raw)

    # 6. Validate target_column
    target_col = raw["target_column"]
    if not isinstance(target_col, str) or not target_col.strip():
        raise ConfigurationError(f"Invalid target_column: {target_col!r}.")

    # 7. Validate split_ids
    split_raw = raw["split_ids"]
    if not isinstance(split_raw, dict):
        raise ConfigurationError("split_ids must be an object with train, validation, and test keys.")
    _reject_unknown_keys(split_raw, ALLOWED_SPLIT_KEYS, "split_ids")
    missing_splits = ALLOWED_SPLIT_KEYS - set(split_raw.keys())
    if missing_splits:
        raise ConfigurationError(f"Missing split partition key(s): {sorted(list(missing_splits))}.")

    parsed_splits: Dict[str, Tuple[str, ...]] = {}
    for part in ("train", "validation", "test"):
        ids = split_raw[part]
        if not isinstance(ids, (list, tuple)) or not ids:
            raise ConfigurationError(f"Split partition '{part}' must be a non-empty list of record IDs.")
        cleaned_ids = []
        for rec_id in ids:
            if not isinstance(rec_id, str) or not rec_id.strip():
                raise ConfigurationError(f"Invalid record_id '{rec_id}' in split '{part}'.")
            cleaned_ids.append(rec_id.strip())
        if len(cleaned_ids) != len(set(cleaned_ids)):
            raise ConfigurationError(f"Duplicate record IDs found within '{part}' split: {cleaned_ids}.")
        parsed_splits[part] = tuple(cleaned_ids)

    # Validate split disjointness
    train_set = set(parsed_splits["train"])
    val_set = set(parsed_splits["validation"])
    test_set = set(parsed_splits["test"])

    if train_set.intersection(val_set):
        raise ConfigurationError("Split overlap detected between 'train' and 'validation' partitions.")
    if train_set.intersection(test_set):
        raise ConfigurationError("Split overlap detected between 'train' and 'test' partitions.")
    if val_set.intersection(test_set):
        raise ConfigurationError("Split overlap detected between 'validation' and 'test' partitions.")

    split_ids = SplitIDs(
        train=parsed_splits["train"],
        validation=parsed_splits["validation"],
        test=parsed_splits["test"],
    )

    # 8. Validate algorithm
    algo_raw = raw["algorithm"]
    if not isinstance(algo_raw, dict):
        raise ConfigurationError("algorithm must be an object.")
    _reject_unknown_keys(algo_raw, ALLOWED_ALGORITHM_KEYS, "algorithm")
    if "name" not in algo_raw or "parameters" not in algo_raw:
        raise ConfigurationError("algorithm must contain 'name' and 'parameters'.")

    algo_name = str(algo_raw["name"]).strip().lower()
    if algo_name != "logistic_regression":
        raise ConfigurationError(
            f"Unsupported algorithm '{algo_name}'. Only 'logistic_regression' is supported."
        )

    params_raw = algo_raw["parameters"]
    if not isinstance(params_raw, dict):
        raise ConfigurationError("algorithm.parameters must be an object.")
    _reject_unknown_keys(params_raw, ALLOWED_ALGORITHM_PARAMS, "algorithm.parameters")
    missing_params = ALLOWED_ALGORITHM_PARAMS - set(params_raw.keys())
    if missing_params:
        raise ConfigurationError(f"Missing algorithm parameter(s): {sorted(list(missing_params))}.")

    lr = params_raw["learning_rate"]
    if not isinstance(lr, (int, float)) or isinstance(lr, bool) or lr <= 0 or not math.isfinite(lr):
        raise ConfigurationError(f"learning_rate must be a positive finite float, got {lr!r}.")

    epochs = params_raw["max_epochs"]
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1 or epochs > 1:
        raise ConfigurationError(f"max_epochs must be exactly 1 for bounded smoke run, got {epochs!r}.")

    steps = params_raw["max_steps"]
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1 or steps > 20:
        raise ConfigurationError(f"max_steps must be an integer between 1 and 20, got {steps!r}.")

    algorithm = AlgorithmSettings(
        name=algo_name,
        learning_rate=float(lr),
        max_epochs=epochs,
        max_steps=steps,
    )

    # 9. Validate preprocessing
    preproc_raw = raw["preprocessing"]
    if not isinstance(preproc_raw, dict):
        raise ConfigurationError("preprocessing must be an object.")
    _reject_unknown_keys(preproc_raw, ALLOWED_PREPROCESSING_KEYS, "preprocessing")
    missing_prep = ALLOWED_PREPROCESSING_KEYS - set(preproc_raw.keys())
    if missing_prep:
        raise ConfigurationError(f"Missing preprocessing key(s): {sorted(list(missing_prep))}.")

    scaling = str(preproc_raw["scaling"]).strip().lower()
    if scaling not in ("none", "standard"):
        raise ConfigurationError(f"Unsupported scaling '{scaling}'. Must be 'none' or 'standard'.")

    imputation = str(preproc_raw["imputation"]).strip().lower()
    if imputation != "none":
        raise ConfigurationError(f"Unsupported imputation '{imputation}'. Must be 'none'.")

    preprocessing = PreprocessingSettings(scaling=scaling, imputation=imputation)

    # 10. Validate environment
    env_raw = raw["environment"]
    if not isinstance(env_raw, dict):
        raise ConfigurationError("environment must be an object.")
    _reject_unknown_keys(env_raw, ALLOWED_ENVIRONMENT_KEYS, "environment")
    missing_env = ALLOWED_ENVIRONMENT_KEYS - set(env_raw.keys())
    if missing_env:
        raise ConfigurationError(f"Missing environment key(s): {sorted(list(missing_env))}.")

    py_ver = str(env_raw["python_version"]).strip()
    deps_raw = env_raw["dependencies"]
    if not isinstance(deps_raw, dict):
        raise ConfigurationError("environment.dependencies must be an object mapping names to versions.")
    dependencies = {str(k).strip(): str(v).strip() for k, v in deps_raw.items()}

    environment = EnvironmentSettings(python_version=py_ver, dependencies=dependencies)

    return PipelineConfig(
        schema_version=schema_version,
        seed=seed,
        feature_order=feature_order,
        target_column=target_col,
        split_ids=split_ids,
        algorithm=algorithm,
        preprocessing=preprocessing,
        environment=environment,
    )


def config_to_dict(config: PipelineConfig) -> Dict[str, Any]:
    """Serialize a PipelineConfig object to a standard Python dictionary."""
    return {
        "schema_version": config.schema_version,
        "seed": config.seed,
        "feature_order": list(config.feature_order),
        "target_column": config.target_column,
        "split_ids": {
            "train": list(config.split_ids.train),
            "validation": list(config.split_ids.validation),
            "test": list(config.split_ids.test),
        },
        "algorithm": {
            "name": config.algorithm.name,
            "parameters": {
                "learning_rate": config.algorithm.learning_rate,
                "max_epochs": config.algorithm.max_epochs,
                "max_steps": config.algorithm.max_steps,
            },
        },
        "preprocessing": {
            "scaling": config.preprocessing.scaling,
            "imputation": config.preprocessing.imputation,
        },
        "environment": {
            "python_version": config.environment.python_version,
            "dependencies": dict(config.environment.dependencies),
        },
    }


def save_config(config: PipelineConfig, file_path: str) -> None:
    """Save configuration to a JSON file."""
    data = config_to_dict(config)
    with open(file_path, mode="w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_config(file_path: Optional[str] = None) -> PipelineConfig:
    """Load, parse, and validate configuration from a JSON file."""
    path = file_path or DEFAULT_CONFIG_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, mode="r", encoding="utf-8") as f:
        try:
            raw = json.load(f)
        except json.JSONDecodeError as e:
            raise ConfigurationError(f"Corrupted or invalid JSON in {path}: {e}")
    return config_from_dict(raw)


def load_fixture(fixture_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load and parse the synthetic CSV fixture."""
    path = fixture_path or DEFAULT_FIXTURE_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"Fixture file not found: {path}")

    rows: List[Dict[str, Any]] = []
    with open(path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV file: {path}")

        for raw_row in reader:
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

    if len(rows) != 8:
        raise ValueError(f"Fixture must contain exactly 8 rows, found {len(rows)}.")

    return rows


def reconstruct_splits(
    rows: List[Dict[str, Any]], config: PipelineConfig
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Reconstruct train, validation, and test splits strictly from config.split_ids."""
    row_map = {r["record_id"]: r for r in rows}

    def _collect(ids: Tuple[str, ...], part_name: str) -> List[Dict[str, Any]]:
        part_rows = []
        for rid in ids:
            if rid not in row_map:
                raise ConfigurationError(
                    f"Record ID '{rid}' specified in {part_name} split does not exist in fixture."
                )
            part_rows.append(row_map[rid])
        return part_rows

    train_rows = _collect(config.split_ids.train, "train")
    val_rows = _collect(config.split_ids.validation, "validation")
    test_rows = _collect(config.split_ids.test, "test")

    return train_rows, val_rows, test_rows


def extract_features(
    records: List[Dict[str, Any]], feature_order: Tuple[str, ...], target_column: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract ordered feature matrix X and label vector y according to configuration."""
    X_list = []
    y_list = []

    for r in records:
        for f in feature_order:
            if f not in r:
                raise ConfigurationError(f"Feature '{f}' missing from dataset record: {r}.")
        X_list.append([float(r[f]) for f in feature_order])
        if target_column not in r:
            raise ConfigurationError(f"Target column '{target_column}' missing from record: {r}.")
        y_list.append(int(r[target_column]))

    X = np.array(X_list, dtype=np.float64)
    y = np.array(y_list, dtype=np.int64)

    # Validate feature shape
    expected_dim = len(feature_order)
    if X.shape[1] != expected_dim:
        raise ConfigurationError(
            f"Input feature dimension mismatch: expected {expected_dim}, got {X.shape[1]}."
        )

    return X, y


class TinyLogisticRegression:
    """CPU-only linear classifier with bounded training steps and deterministic seed."""

    def __init__(self, random_seed: int) -> None:
        self.random_seed = random_seed
        self.rng = np.random.RandomState(random_seed)
        self.weights: Optional[np.ndarray] = None
        self.bias: float = 0.0
        self.training_steps: int = 0
        self.loss_history: List[float] = []

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z_clipped = np.clip(z, -250.0, 250.0)
        return 1.0 / (1.0 + np.exp(-z_clipped))

    @staticmethod
    def compute_bce_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
        eps = 1e-15
        p = np.clip(y_prob, eps, 1.0 - eps)
        loss = -np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p))
        return float(loss)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        learning_rate: float,
        max_epochs: int,
        max_steps: int,
    ) -> TinyLogisticRegression:
        n_samples, n_features = X.shape

        self.weights = self.rng.normal(loc=0.0, scale=0.01, size=(n_features,)).astype(np.float64)
        self.bias = 0.0
        self.training_steps = 0
        self.loss_history.clear()

        for _ in range(max_epochs):
            for i in range(n_samples):
                if self.training_steps >= max_steps:
                    break

                xi = X[i : i + 1]
                yi = y[i : i + 1]

                linear_output = np.dot(xi, self.weights) + self.bias
                y_pred_prob = self._sigmoid(linear_output)

                error = y_pred_prob - yi
                grad_w = np.dot(xi.T, error).flatten()
                grad_b = float(np.sum(error))

                self.weights -= learning_rate * grad_w
                self.bias -= learning_rate * grad_b
                self.training_steps += 1

                step_loss = self.compute_bce_loss(yi, y_pred_prob)
                self.loss_history.append(step_loss)

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Model has not been fitted.")
        linear_output = np.dot(X, self.weights) + self.bias
        return self._sigmoid(linear_output).flatten()

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(np.int64)


def run_pipeline(
    config: PipelineConfig, fixture_path: Optional[str] = None
) -> Dict[str, Any]:
    """Execute classification pipeline strictly controlled by PipelineConfig."""
    rows = load_fixture(fixture_path)
    train_rows, val_rows, test_rows = reconstruct_splits(rows, config)

    X_train, y_train = extract_features(train_rows, config.feature_order, config.target_column)
    X_val, y_val = extract_features(val_rows, config.feature_order, config.target_column)
    X_test, y_test = extract_features(test_rows, config.feature_order, config.target_column)

    model = TinyLogisticRegression(random_seed=config.seed)
    model.fit(
        X_train,
        y_train,
        learning_rate=config.algorithm.learning_rate,
        max_epochs=config.algorithm.max_epochs,
        max_steps=config.algorithm.max_steps,
    )

    train_probs = model.predict_proba(X_train)
    train_preds = model.predict(X_train)
    val_probs = model.predict_proba(X_val)
    val_preds = model.predict(X_val)
    test_probs = model.predict_proba(X_test)
    test_preds = model.predict(X_test)

    train_loss = TinyLogisticRegression.compute_bce_loss(y_train, train_probs)
    val_loss = TinyLogisticRegression.compute_bce_loss(y_val, val_probs)
    test_loss = TinyLogisticRegression.compute_bce_loss(y_test, test_probs)

    return {
        "status": "SUCCESS",
        "task_id": "R43-T047",
        "schema_version": config.schema_version,
        "seed": config.seed,
        "feature_order": list(config.feature_order),
        "split_ids": {
            "train": list(config.split_ids.train),
            "validation": list(config.split_ids.validation),
            "test": list(config.split_ids.test),
        },
        "training_steps_recorded": model.training_steps,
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
    }


def main() -> None:
    """CLI execution entrypoint."""
    print("Loading and validating configuration...")
    cfg = load_config()
    print(f"Schema Version: {cfg.schema_version}, Seed: {cfg.seed}")
    res = run_pipeline(cfg)
    print(f"Status: {res['status']}")
    print(f"Steps executed: {res['training_steps_recorded']}")
    print(f"Train Loss: {res['metrics']['train_loss']:.4f}")
    print(f"Val Loss:   {res['metrics']['val_loss']:.4f}")
    print(f"Test Loss:  {res['metrics']['test_loss']:.4f}")
    print(f"Test Predictions: {res['predictions']['test_pred_labels']}")


if __name__ == "__main__":
    main()
