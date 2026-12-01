"""Training-only numeric preprocessing contract for R43-T025.

All synthetic fixture results are for pipeline verification only and do not
represent real-world or clinical performance.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


class PreprocessingContractError(ValueError):
    """Raised when feature order, label set, missing-value policy, or split isolation fails."""


def load_fixture(fixture_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the synthetic fixture JSON from disk."""
    path = fixture_path or (Path(__file__).resolve().parent / "fixture.json")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def fixed_stratified_split(
    records: Sequence[Mapping[str, Any]],
) -> Dict[str, List[Mapping[str, Any]]]:
    """Return the documented fixed stratified, group-isolated split."""
    by_id = {row["record_id"]: row for row in records}
    return {
        "train": [by_id["syn-001"], by_id["syn-002"], by_id["syn-005"], by_id["syn-006"]],
        "validation": [by_id["syn-003"], by_id["syn-007"]],
        "test": [by_id["syn-004"], by_id["syn-008"]],
    }


def _validate_finite_number(value: Any, field: str, record_id: str) -> float:
    if value is None:
        raise PreprocessingContractError(
            f"Record '{record_id}' field '{field}' violates missing-value policy ('reject')."
        )
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PreprocessingContractError(
            f"Record '{record_id}' field '{field}' must be numeric, got {type(value).__name__}."
        )
    num = float(value)
    if not math.isfinite(num):
        raise PreprocessingContractError(
            f"Record '{record_id}' field '{field}' must be finite, got {value!r}."
        )
    return num


class TrainingOnlyNumericPreprocessor:
    """Standardizes numeric features using statistics fit on training rows only."""

    FEATURE_ORDER: Tuple[str, ...] = ("x1", "x2")
    ALLOWED_LABELS = frozenset({0, 1})
    MISSING_POLICY = "reject"

    def __init__(self) -> None:
        self.means_: Optional[Tuple[float, float]] = None
        self.stds_: Optional[Tuple[float, float]] = None
        self.train_record_ids_: Tuple[str, ...] = ()
        self.is_fitted_: bool = False

    def fit(self, train_rows: Sequence[Mapping[str, Any]]) -> "TrainingOnlyNumericPreprocessor":
        """Fit per-feature mean and std on training rows only."""
        if not train_rows:
            raise PreprocessingContractError("train_rows must be non-empty.")

        cols: List[List[float]] = [[], []]
        train_ids: List[str] = []
        for row in train_rows:
            rid = str(row.get("record_id", ""))
            if not rid:
                raise PreprocessingContractError("Training row is missing record_id.")
            for idx, feat in enumerate(self.FEATURE_ORDER):
                if feat not in row:
                    raise PreprocessingContractError(
                        f"Record '{rid}' missing required feature '{feat}'."
                    )
                cols[idx].append(_validate_finite_number(row[feat], feat, rid))

            label = row.get("label")
            if isinstance(label, bool) or label not in self.ALLOWED_LABELS:
                raise PreprocessingContractError(
                    f"Record '{rid}' has invalid label {label!r}; allowed={sorted(self.ALLOWED_LABELS)}."
                )
            train_ids.append(rid)

        means: List[float] = []
        stds: List[float] = []
        n = float(len(train_rows))
        for col in cols:
            mean = sum(col) / n
            var = sum((v - mean) ** 2 for v in col) / n
            std = math.sqrt(var)
            means.append(mean)
            stds.append(std if std > 0.0 else 1.0)

        self.means_ = (means[0], means[1])
        self.stds_ = (stds[0], stds[1])
        self.train_record_ids_ = tuple(train_ids)
        self.is_fitted_ = True
        return self

    def transform(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        feature_order: Sequence[str] = FEATURE_ORDER,
        check_held_out: bool = False,
    ) -> Dict[str, Any]:
        """Transform rows using frozen training statistics; never mutates fitted state."""
        if not self.is_fitted_ or self.means_ is None or self.stds_ is None:
            raise RuntimeError("Preprocessor must be fit on training rows before transform().")
        if tuple(feature_order) != self.FEATURE_ORDER:
            raise PreprocessingContractError(
                f"Feature order mismatch: expected {list(self.FEATURE_ORDER)}, got {list(feature_order)}."
            )
        if not rows:
            raise PreprocessingContractError("rows must be non-empty.")

        train_set = set(self.train_record_ids_)
        matrix: List[List[float]] = []
        for row in rows:
            rid = str(row.get("record_id", ""))
            if check_held_out and rid in train_set:
                raise PreprocessingContractError(
                    f"Contamination detected: held-out transform received training record_id '{rid}'."
                )
            transformed_row: List[float] = []
            for idx, feat in enumerate(self.FEATURE_ORDER):
                if feat not in row:
                    raise PreprocessingContractError(
                        f"Record '{rid}' missing required feature '{feat}'."
                    )
                val = _validate_finite_number(row[feat], feat, rid)
                transformed_row.append((val - self.means_[idx]) / self.stds_[idx])
            matrix.append(transformed_row)

        return {
            "pipeline_verification_only": True,
            "values": matrix,
            "dtype": "float64",
            "shape": (len(matrix), len(self.FEATURE_ORDER)),
            "feature_order": list(self.FEATURE_ORDER),
        }
