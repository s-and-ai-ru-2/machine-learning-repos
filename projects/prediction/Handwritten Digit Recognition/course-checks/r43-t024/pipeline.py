"""Evaluation metric verification for R43-T024 (Handwritten Digit Recognition).

All synthetic fixture results are for pipeline verification only and do not
represent real-world or clinical performance.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

ZeroDivPolicy = Union[float, str]


def load_fixture(fixture_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the synthetic 4x4 grayscale image fixture from disk."""
    path = fixture_path or (Path(__file__).resolve().parent / "fixture.json")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def fixed_group_split(
    records: Sequence[Mapping[str, Any]],
) -> Dict[str, List[Mapping[str, Any]]]:
    """Partition the 6-image fixture into disjoint, group-isolated train/val/test splits."""
    by_id = {row["record_id"]: row for row in records}
    return {
        "train": [by_id["img-001"], by_id["img-004"]],
        "validation": [by_id["img-002"], by_id["img-005"]],
        "test": [by_id["img-003"], by_id["img-006"]],
    }


def _safe_divide(numerator: int, denominator: int, zero_division: ZeroDivPolicy) -> float:
    if denominator == 0:
        if zero_division == "raise":
            raise ZeroDivisionError("Metric denominator is zero.")
        if isinstance(zero_division, (int, float)) and not isinstance(zero_division, bool):
            return float(zero_division)
        raise ValueError(f"Unsupported zero_division policy: {zero_division!r}")
    return numerator / denominator


def binary_precision_recall_f1(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    pos_label: int = 1,
    zero_division: ZeroDivPolicy = 0.0,
) -> Dict[str, Any]:
    """Compute binary precision, recall, F1, and accuracy with explicit zero-denominator policy."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and have equal length.")

    tp = sum(1 for t, p in zip(y_true, y_pred) if t == pos_label and p == pos_label)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t != pos_label and p == pos_label)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == pos_label and p != pos_label)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)

    precision = _safe_divide(tp, tp + fp, zero_division)
    recall = _safe_divide(tp, tp + fn, zero_division)
    f1 = (
        0.0
        if (precision + recall) == 0.0 and zero_division != "raise"
        else _safe_divide(2 * tp, 2 * tp + fp + fn, zero_division)
    )
    return {
        "averaging": "binary",
        "pos_label": pos_label,
        "zero_division": zero_division,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": correct / len(y_true),
    }


def predict_diagonal_threshold(
    records: Sequence[Mapping[str, Any]],
    *,
    threshold: float = 128.0,
) -> List[int]:
    """Predict binary label from mean main-diagonal pixel intensity of 4x4 grayscale images."""
    preds: List[int] = []
    for row in records:
        pixels = row["pixels"]
        if len(pixels) != 4 or any(len(r) != 4 for r in pixels):
            raise ValueError(f"Record '{row.get('record_id')}' must be a 4x4 pixel grid.")
        diag_mean = sum(pixels[i][i] for i in range(4)) / 4.0
        preds.append(1 if diag_mean >= threshold else 0)
    return preds
