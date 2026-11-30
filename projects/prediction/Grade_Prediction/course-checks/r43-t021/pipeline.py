"""Offline CPU-only schema validator and synthetic pipeline check for Grade Prediction.

This module implements the bounded dataset contract for:
    record_id, group_id, x1, x2, label

All failures report (record_id, field, reason) explicitly without silently dropping
records. Fixture results are strictly for synthetic pipeline verification, not
evidence of real-world or clinical performance.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REQUIRED_FIELDS: Tuple[str, ...] = ("record_id", "group_id", "x1", "x2", "label")
DEFAULT_SEED: int = 43021
DEFAULT_FIXTURE_PATH: Path = Path(__file__).resolve().parent / "fixture.json"


@dataclass(frozen=True)
class ValidationFailure:
    """Explicit record-level schema validation failure."""

    record_id: str
    field: str
    reason: str
    row_index: int


@dataclass(frozen=True)
class ValidationResult:
    """Aggregate result of schema validation without silent record dropping."""

    is_valid: bool
    total_records: int
    valid_records: Tuple[Dict[str, Any], ...]
    failures: Tuple[ValidationFailure, ...]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize validation result to a JSON-compatible dictionary."""
        return {
            "is_valid": self.is_valid,
            "total_records": self.total_records,
            "valid_record_count": len(self.valid_records),
            "failure_count": len(self.failures),
            "failures": [asdict(failure) for failure in self.failures],
        }


def _validate_identifier(value: Any, field_name: str) -> Optional[str]:
    """Return an error reason if an identifier is missing, non-string, or blank."""
    if value is None:
        return f"missing {field_name}"
    if not isinstance(value, str):
        return f"{field_name} must be a non-empty string, got {type(value).__name__}"
    if not value.strip():
        return f"empty or whitespace-only {field_name}"
    return None


def _validate_numeric_feature(value: Any, field_name: str) -> Optional[str]:
    """Return an error reason if a numeric feature is missing, boolean, text, tensor, or non-finite."""
    if value is None:
        return f"missing numeric value for {field_name}"
    if isinstance(value, bool):
        return f"malformed numeric data in {field_name}: boolean is not allowed"
    if isinstance(value, str):
        return f"malformed text data in {field_name}: expected finite number, got str"
    if isinstance(value, (list, tuple, dict, set)):
        return (
            f"malformed tensor/sequence data in {field_name}: "
            f"expected scalar number, got {type(value).__name__}"
        )
    if not isinstance(value, (int, float)):
        return f"malformed data in {field_name}: expected int or float, got {type(value).__name__}"
    if not math.isfinite(float(value)):
        return f"non-finite numeric value in {field_name}: {value}"
    return None


def _validate_label(value: Any) -> Optional[str]:
    """Return an error reason if the binary classification label is invalid."""
    if value is None:
        return "missing label"
    if isinstance(value, bool):
        return "malformed label: boolean is not allowed; expected integer 0 or 1"
    if isinstance(value, str):
        return "malformed text data in label: expected integer 0 or 1, got str"
    if isinstance(value, (list, tuple, dict, set)):
        return (
            "malformed tensor/sequence data in label: "
            f"expected scalar integer 0 or 1, got {type(value).__name__}"
        )
    if not isinstance(value, int):
        return f"malformed label: expected int in {{0, 1}}, got {type(value).__name__}"
    if value not in (0, 1):
        return f"invalid label value {value}: expected 0 or 1"
    return None


def validate_schema(records: Sequence[Mapping[str, Any]]) -> ValidationResult:
    """Validate classification input records without silently dropping failures.

    Every input record is accounted for. Any record with one or more invalid fields,
    missing identifiers, or duplicate record_id produces explicit ValidationFailure
    entries containing record_id, field, and reason.
    """
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise TypeError("records must be a sequence of record mappings")

    seen_record_ids: Dict[str, int] = {}
    valid_records: List[Dict[str, Any]] = []
    failures: List[ValidationFailure] = []

    for row_index, record in enumerate(records):
        if not isinstance(record, Mapping):
            failures.append(
                ValidationFailure(
                    record_id=f"<non-mapping>@row_{row_index}",
                    field="<record>",
                    reason=f"expected mapping, got {type(record).__name__}",
                    row_index=row_index,
                )
            )
            continue

        raw_record_id = record.get("record_id")
        if isinstance(raw_record_id, str) and raw_record_id.strip():
            display_record_id = raw_record_id
        else:
            display_record_id = f"<missing>@row_{row_index}"

        row_failures: List[ValidationFailure] = []

        # 1. Check required field presence and identifier validity.
        if "record_id" not in record:
            row_failures.append(
                ValidationFailure(
                    record_id=display_record_id,
                    field="record_id",
                    reason="missing required field record_id",
                    row_index=row_index,
                )
            )
        else:
            id_error = _validate_identifier(raw_record_id, "record_id")
            if id_error is not None:
                row_failures.append(
                    ValidationFailure(
                        record_id=display_record_id,
                        field="record_id",
                        reason=id_error,
                        row_index=row_index,
                    )
                )
            elif raw_record_id in seen_record_ids:
                first_index = seen_record_ids[raw_record_id]
                row_failures.append(
                    ValidationFailure(
                        record_id=raw_record_id,
                        field="record_id",
                        reason=f"duplicate record_id (first seen at row {first_index})",
                        row_index=row_index,
                    )
                )
            else:
                seen_record_ids[raw_record_id] = row_index

        if "group_id" not in record:
            row_failures.append(
                ValidationFailure(
                    record_id=display_record_id,
                    field="group_id",
                    reason="missing required field group_id",
                    row_index=row_index,
                )
            )
        else:
            group_error = _validate_identifier(record.get("group_id"), "group_id")
            if group_error is not None:
                row_failures.append(
                    ValidationFailure(
                        record_id=display_record_id,
                        field="group_id",
                        reason=group_error,
                        row_index=row_index,
                    )
                )

        # 2. Check numeric features x1 and x2.
        for feature_name in ("x1", "x2"):
            if feature_name not in record:
                row_failures.append(
                    ValidationFailure(
                        record_id=display_record_id,
                        field=feature_name,
                        reason=f"missing required field {feature_name}",
                        row_index=row_index,
                    )
                )
            else:
                feature_error = _validate_numeric_feature(record.get(feature_name), feature_name)
                if feature_error is not None:
                    row_failures.append(
                        ValidationFailure(
                            record_id=display_record_id,
                            field=feature_name,
                            reason=feature_error,
                            row_index=row_index,
                        )
                    )

        # 3. Check binary classification label.
        if "label" not in record:
            row_failures.append(
                ValidationFailure(
                    record_id=display_record_id,
                    field="label",
                    reason="missing required field label",
                    row_index=row_index,
                )
            )
        else:
            label_error = _validate_label(record.get("label"))
            if label_error is not None:
                row_failures.append(
                    ValidationFailure(
                        record_id=display_record_id,
                        field="label",
                        reason=label_error,
                        row_index=row_index,
                    )
                )

        if row_failures:
            failures.extend(row_failures)
        else:
            valid_records.append(
                {
                    "record_id": str(record["record_id"]),
                    "group_id": str(record["group_id"]),
                    "x1": float(record["x1"]),
                    "x2": float(record["x2"]),
                    "label": int(record["label"]),
                }
            )

    return ValidationResult(
        is_valid=len(failures) == 0,
        total_records=len(records),
        valid_records=tuple(valid_records),
        failures=tuple(failures),
    )


def load_fixture(fixture_path: Path = DEFAULT_FIXTURE_PATH) -> Dict[str, Any]:
    """Load the synthetic fixture JSON file from disk."""
    with fixture_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def fixed_stratified_split(
    records: Sequence[Mapping[str, Any]],
    seed: int = DEFAULT_SEED,
) -> Dict[str, List[Dict[str, Any]]]:
    """Create a deterministic, non-overlapping stratified train/validation/test split.

    Requires all records to pass validate_schema first. For each binary class (0 and 1),
    50% goes to train, 25% to validation, and 25% to test using a fixed RNG seed.
    """
    validation = validate_schema(records)
    if not validation.is_valid:
        formatted = "; ".join(
            f"{item.record_id}:{item.field} ({item.reason})" for item in validation.failures
        )
        raise ValueError(f"Schema validation failed: {formatted}")

    rng = random.Random(seed)
    class_0 = [dict(row) for row in validation.valid_records if row["label"] == 0]
    class_1 = [dict(row) for row in validation.valid_records if row["label"] == 1]

    if len(class_0) < 4 or len(class_1) < 4:
        raise ValueError(
            "Fixed stratified split requires at least 4 records per class (0 and 1)"
        )

    rng.shuffle(class_0)
    rng.shuffle(class_1)

    def _partition_class(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        n_total = len(rows)
        n_val = max(1, n_total // 4)
        n_test = max(1, n_total // 4)
        n_train = n_total - n_val - n_test
        return rows[:n_train], rows[n_train : n_train + n_val], rows[n_train + n_val :]

    train_0, val_0, test_0 = _partition_class(class_0)
    train_1, val_1, test_1 = _partition_class(class_1)

    return {
        "train": sorted(train_0 + train_1, key=lambda r: r["record_id"]),
        "validation": sorted(val_0 + val_1, key=lambda r: r["record_id"]),
        "test": sorted(test_0 + test_1, key=lambda r: r["record_id"]),
    }


def _fit_threshold(train_rows: Sequence[Mapping[str, Any]]) -> float:
    """Compute a deterministic CPU-only midpoint threshold on x1 from training rows."""
    neg_x1 = [float(row["x1"]) for row in train_rows if row["label"] == 0]
    pos_x1 = [float(row["x1"]) for row in train_rows if row["label"] == 1]
    return (max(neg_x1) + min(pos_x1)) / 2.0


def _evaluate_accuracy(rows: Sequence[Mapping[str, Any]], threshold: float) -> float:
    """Evaluate threshold classifier accuracy on a split."""
    correct = sum(
        1 for row in rows if (1 if float(row["x1"]) >= threshold else 0) == int(row["label"])
    )
    return correct / len(rows)


def run_pipeline_verification(
    fixture_path: Path = DEFAULT_FIXTURE_PATH,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Run offline CPU-only schema validation and synthetic pipeline verification."""
    payload = load_fixture(fixture_path)
    records = payload["records"]
    validation = validate_schema(records)
    if not validation.is_valid:
        raise ValueError(f"Fixture failed schema validation: {validation.to_dict()}")

    splits = fixed_stratified_split(validation.valid_records, seed=seed)
    threshold = _fit_threshold(splits["train"])

    return {
        "verification_scope": "synthetic_pipeline_verification_only",
        "not_real_world_performance": True,
        "seed": seed,
        "total_records": validation.total_records,
        "validation_passed": validation.is_valid,
        "split_record_ids": {
            name: [row["record_id"] for row in rows] for name, rows in splits.items()
        },
        "threshold_x1": threshold,
        "split_accuracy": {
            name: _evaluate_accuracy(rows, threshold) for name, rows in splits.items()
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_pipeline_verification(), indent=2))
