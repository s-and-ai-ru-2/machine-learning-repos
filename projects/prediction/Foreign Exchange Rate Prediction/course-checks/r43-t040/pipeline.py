"""Versioned JSON interface for the R43-T040 synthetic teaching check."""

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path


FORMAT_NAME = "r43-t040-saved-pipeline"
FORMAT_VERSION = 1
SCHEMA_VERSION = 1
ALGORITHM = "nearest_class_centroid_x1"
TRAINING_DATA_STATUS = "synthetic_teaching_fixture"
FEATURE_FIELDS = ("record_id", "group_id", "x1", "x2")
TRAINING_FIELDS = FEATURE_FIELDS + ("label",)
_PIPELINE_FIELDS = {
    "format",
    "format_version",
    "schema_version",
    "input_fields",
    "algorithm",
    "classes",
    "centroids",
    "training_data_status",
}


def _validate_records(records, expected_fields, context):
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise ValueError(f"{context} records must be a sequence")

    validated = []
    seen_record_ids = set()
    seen_group_ids = set()
    for index, row in enumerate(records):
        if not isinstance(row, Mapping):
            raise ValueError(f"{context} record {index} must be an object")

        actual_fields = set(row)
        expected = set(expected_fields)
        if actual_fields != expected:
            missing = sorted(expected - actual_fields)
            extra = sorted(actual_fields - expected)
            raise ValueError(
                f"{context} record {index} schema mismatch "
                f"(missing={missing}, extra={extra})"
            )

        for field in ("record_id", "group_id"):
            value = row[field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{context} record {index} field {field!r} must be a "
                    "non-empty string"
                )
        if row["record_id"] in seen_record_ids:
            raise ValueError(f"{context} record_id values must be unique")
        if row["group_id"] in seen_group_ids:
            raise ValueError(f"{context} group_id values must be unique")
        seen_record_ids.add(row["record_id"])
        seen_group_ids.add(row["group_id"])

        for field in ("x1", "x2"):
            value = row[field]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"{context} record {index} field {field!r} must be numeric"
                )
            if not math.isfinite(value):
                raise ValueError(
                    f"{context} record {index} field {field!r} must be finite"
                )

        if "label" in expected_fields:
            label = row["label"]
            if type(label) is not int or label not in (0, 1):
                raise ValueError(
                    f"{context} record {index} field 'label' must be 0 or 1"
                )
        validated.append(row)
    return validated


def fit(training_records, schema_version=SCHEMA_VERSION):
    """Fit class centroids from labelled rows and return JSON-safe parameters."""
    if type(schema_version) is not int or schema_version != SCHEMA_VERSION:
        raise ValueError(f"unsupported input schema version: {schema_version!r}")

    rows = _validate_records(training_records, TRAINING_FIELDS, "training")
    values_by_class = {0: [], 1: []}
    for row in rows:
        values_by_class[row["label"]].append(row["x1"])
    if not all(values_by_class.values()):
        raise ValueError("training records must contain both labels 0 and 1")

    centroids = {
        str(label): sum(values) / len(values)
        for label, values in values_by_class.items()
    }
    return {
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "input_fields": list(FEATURE_FIELDS),
        "algorithm": ALGORITHM,
        "classes": [0, 1],
        "centroids": centroids,
        "training_data_status": TRAINING_DATA_STATUS,
    }


def validate_pipeline(pipeline):
    """Reject unsupported or malformed saved configurations and parameters."""
    if not isinstance(pipeline, Mapping):
        raise ValueError("pipeline must be a JSON object")
    if set(pipeline) != _PIPELINE_FIELDS:
        raise ValueError("pipeline schema mismatch")
    if pipeline["format"] != FORMAT_NAME:
        raise ValueError(f"unsupported pipeline format: {pipeline['format']!r}")
    if (
        type(pipeline["format_version"]) is not int
        or pipeline["format_version"] != FORMAT_VERSION
    ):
        raise ValueError(
            f"unsupported pipeline format version: "
            f"{pipeline['format_version']!r}"
        )
    if (
        type(pipeline["schema_version"]) is not int
        or pipeline["schema_version"] != SCHEMA_VERSION
    ):
        raise ValueError(
            f"unsupported pipeline schema version: "
            f"{pipeline['schema_version']!r}"
        )
    if pipeline["input_fields"] != list(FEATURE_FIELDS):
        raise ValueError("pipeline input schema mismatch")
    if pipeline["algorithm"] != ALGORITHM:
        raise ValueError(f"unsupported algorithm: {pipeline['algorithm']!r}")
    if (
        not isinstance(pipeline["classes"], list)
        or any(type(label) is not int for label in pipeline["classes"])
        or pipeline["classes"] != [0, 1]
    ):
        raise ValueError("pipeline classes must be [0, 1]")
    if pipeline["training_data_status"] != TRAINING_DATA_STATUS:
        raise ValueError("pipeline training data status is not synthetic")

    centroids = pipeline["centroids"]
    if not isinstance(centroids, Mapping) or set(centroids) != {"0", "1"}:
        raise ValueError("pipeline centroids must contain classes '0' and '1'")
    for label, centroid in centroids.items():
        if (
            isinstance(centroid, bool)
            or not isinstance(centroid, (int, float))
            or not math.isfinite(centroid)
        ):
            raise ValueError(f"pipeline centroid for class {label} must be finite")
    return pipeline


def save_pipeline(pipeline, path):
    """Validate and write a pipeline as UTF-8 JSON, never as executable pickle."""
    validate_pipeline(pipeline)
    Path(path).write_text(
        json.dumps(pipeline, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_pipeline(path):
    """Load and validate a JSON pipeline without loading executable objects."""
    with Path(path).open(encoding="utf-8") as pipeline_file:
        pipeline = json.load(pipeline_file)
    return validate_pipeline(pipeline)


def predict(pipeline, request):
    """Return record IDs and binary predictions for a versioned inference request."""
    validate_pipeline(pipeline)
    if not isinstance(request, Mapping) or set(request) != {
        "schema_version",
        "records",
    }:
        raise ValueError("inference request schema mismatch")
    if (
        type(request["schema_version"]) is not int
        or request["schema_version"] != SCHEMA_VERSION
    ):
        raise ValueError(
            f"unsupported input schema version: {request['schema_version']!r}"
        )

    rows = _validate_records(request["records"], FEATURE_FIELDS, "inference")
    centroids = pipeline["centroids"]
    predictions = []
    for row in rows:
        distances = {
            label: abs(row["x1"] - centroids[str(label)])
            for label in pipeline["classes"]
        }
        prediction = min(distances, key=lambda label: (distances[label], label))
        predictions.append(
            {"record_id": row["record_id"], "prediction": prediction}
        )
    return predictions
