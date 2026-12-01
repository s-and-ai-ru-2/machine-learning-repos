"""Error Analysis Classification Pipeline for Stock Price Prediction Smoke Run.

Task ID: R43-T048
Student: Antriksh (Enrollment: 2601010048)
Repository: machine-learning-repos
Project: Stock Price Prediction
"""

from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

DEFAULT_RANDOM_SEED: int = 42
DEFAULT_INJECTED_ERROR_ID: str = "rec_004"
DEFAULT_FIXTURE_PATH: str = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "synthetic_fixture.csv"
)

REQUIRED_SCHEMA: List[str] = ["record_id", "group_id", "x1", "x2", "label"]


@dataclass(frozen=True)
class ErrorRecord:
    """Individual misclassified observation details."""

    record_id: str
    expected: int
    predicted: int
    reason_category: str


@dataclass(frozen=True)
class ErrorReportSummary:
    """Aggregate statistics for classification error analysis."""

    total_records: int
    correct_count: int
    error_count: int
    error_rate: float
    errors_by_category: Dict[str, int]


@dataclass(frozen=True)
class ErrorReport:
    """Complete error analysis report."""

    summary: ErrorReportSummary
    detailed_errors: Tuple[ErrorRecord, ...]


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
    """Validate records against required schema and constraints."""
    if not records:
        raise ValueError("Record list cannot be empty.")

    seen_ids = set()
    for idx, r in enumerate(records):
        for col in REQUIRED_SCHEMA:
            if col not in r:
                raise ValueError(f"Record {idx} missing required schema column: '{col}'.")
        rid = r["record_id"]
        if rid in seen_ids:
            raise ValueError(f"Duplicate record_id '{rid}' at index {idx}.")
        seen_ids.add(rid)

        if not math.isfinite(r["x1"]) or not math.isfinite(r["x2"]):
            raise ValueError(f"Non-finite feature values in record {idx}.")
        if r["label"] not in (0, 1):
            raise ValueError(f"Label must be 0 or 1, got {r['label']} at index {idx}.")


class TinyLogisticRegression:
    """CPU-only linear classifier with deterministic seed."""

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


def generate_error_report(
    records: List[Dict[str, Any]],
    predictions: Dict[str, int],
    probabilities: Optional[Dict[str, float]] = None,
    injected_error_id: Optional[str] = DEFAULT_INJECTED_ERROR_ID,
) -> ErrorReport:
    """Generate structured classification error analysis report.

    Args:
        records: List of validated records with 'record_id' and 'label'.
        predictions: Mapping from record_id to predicted binary label.
        probabilities: Optional mapping from record_id to positive class probability.
        injected_error_id: Optional ID of deliberately injected wrong prediction.

    Returns:
        ErrorReport containing aggregate summary and detailed error records.
    """
    validate_records(records)

    detailed_errors: List[ErrorRecord] = []
    category_counts: Dict[str, int] = {}
    correct_count = 0

    probs = probabilities or {}

    for r in records:
        rid = r["record_id"]
        expected = int(r["label"])
        if rid not in predictions:
            raise ValueError(f"Missing prediction for record_id '{rid}'.")

        pred = int(predictions[rid])

        if pred == expected:
            correct_count += 1
        else:
            # Determine reason category
            if rid == injected_error_id:
                reason = "injected_test_error"
            else:
                prob = probs.get(rid, 0.5)
                if abs(prob - 0.5) <= 0.15:
                    reason = "threshold_boundary"
                else:
                    reason = "classification_mismatch"

            detailed_errors.append(
                ErrorRecord(
                    record_id=rid,
                    expected=expected,
                    predicted=pred,
                    reason_category=reason,
                )
            )
            category_counts[reason] = category_counts.get(reason, 0) + 1

    total_records = len(records)
    error_count = len(detailed_errors)
    error_rate = error_count / total_records if total_records > 0 else 0.0

    summary = ErrorReportSummary(
        total_records=total_records,
        correct_count=correct_count,
        error_count=error_count,
        error_rate=error_rate,
        errors_by_category=category_counts,
    )

    return ErrorReport(summary=summary, detailed_errors=tuple(detailed_errors))


def run_pipeline(
    fixture_path: Optional[str] = None,
    seed: int = DEFAULT_RANDOM_SEED,
    injected_error_id: Optional[str] = DEFAULT_INJECTED_ERROR_ID,
) -> Dict[str, Any]:
    """Execute classification pipeline and generate error analysis report."""
    records = load_fixture(fixture_path)
    validate_records(records)

    # Train partition
    train_records = [r for r in records if r.get("split") == "train"]
    if not train_records:
        train_records = records[:4]

    X_train = np.array([[float(r["x1"]), float(r["x2"])] for r in train_records], dtype=np.float64)
    y_train = np.array([int(r["label"]) for r in train_records], dtype=np.int64)

    model = TinyLogisticRegression(seed=seed)
    model.fit(X_train, y_train, lr=0.05, steps=4)

    X_all = np.array([[float(r["x1"]), float(r["x2"])] for r in records], dtype=np.float64)
    probs_arr = model.predict_proba(X_all)
    preds_arr = model.predict(X_all)

    predictions: Dict[str, int] = {}
    probabilities: Dict[str, float] = {}

    for idx, r in enumerate(records):
        rid = r["record_id"]
        pred_val = int(preds_arr[idx])

        # Deliberately invert prediction for injected_error_id to produce testable error
        if injected_error_id and rid == injected_error_id:
            pred_val = 1 - int(r["label"])

        predictions[rid] = pred_val
        probabilities[rid] = float(probs_arr[idx])

    report = generate_error_report(
        records=records,
        predictions=predictions,
        probabilities=probabilities,
        injected_error_id=injected_error_id,
    )

    return {
        "status": "SUCCESS",
        "task_id": "R43-T048",
        "seed": seed,
        "injected_error_id": injected_error_id,
        "summary": asdict(report.summary),
        "detailed_errors": [asdict(e) for e in report.detailed_errors],
        "predictions": predictions,
        "probabilities": probabilities,
    }


def main() -> None:
    print("Running Stock Price Prediction Error-Analysis Smoke Pipeline...")
    res = run_pipeline()
    print(f"Status: {res['status']}")
    print(f"Summary: {res['summary']}")
    print(f"Detailed Errors: {res['detailed_errors']}")


if __name__ == "__main__":
    main()
