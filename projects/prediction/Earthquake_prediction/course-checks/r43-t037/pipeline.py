"""Standard-library pipeline verification for the R43-T037 synthetic fixture."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence


ALLOWED_CONFIG_FIELDS = {
    "seed",
    "schema_version",
    "feature_order",
    "split_ids",
    "algorithm",
}
ALLOWED_ALGORITHM_FIELDS = {"name", "threshold", "positive_label"}
ALLOWED_SPLIT_FIELDS = {"train", "validation", "test"}
FEATURE_NAMES = ["x1", "x2"]


class ConfigurationError(ValueError):
    pass


def load_json(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ConfigurationError("JSON root must be an object")
    return value


def validate_config(config: Mapping) -> dict:
    unknown = set(config) - ALLOWED_CONFIG_FIELDS
    if unknown:
        raise ConfigurationError("unknown configuration field(s): " + ", ".join(sorted(unknown)))

    missing = ALLOWED_CONFIG_FIELDS - set(config)
    if missing:
        raise ConfigurationError("missing configuration field(s): " + ", ".join(sorted(missing)))
    if not isinstance(config["seed"], int) or isinstance(config["seed"], bool):
        raise ConfigurationError("seed must be an integer")
    if config["schema_version"] != 1:
        raise ConfigurationError("unsupported schema_version")
    if config["feature_order"] != FEATURE_NAMES:
        raise ConfigurationError("feature_order must be exactly ['x1', 'x2']")

    split_ids = config["split_ids"]
    if not isinstance(split_ids, dict) or set(split_ids) != ALLOWED_SPLIT_FIELDS:
        raise ConfigurationError("split_ids must contain train, validation, and test only")

    all_ids = []
    for split_name in ("train", "validation", "test"):
        ids = split_ids[split_name]
        if not isinstance(ids, list) or not ids or any(not isinstance(value, str) for value in ids):
            raise ConfigurationError("split ID lists must be non-empty arrays of strings")
        all_ids.extend(ids)
    if len(all_ids) != len(set(all_ids)):
        raise ConfigurationError("split IDs must not overlap")

    algorithm = config["algorithm"]
    if not isinstance(algorithm, dict):
        raise ConfigurationError("algorithm must be an object")
    unknown_algorithm = set(algorithm) - ALLOWED_ALGORITHM_FIELDS
    if unknown_algorithm:
        raise ConfigurationError("unknown algorithm field(s): " + ", ".join(sorted(unknown_algorithm)))
    missing_algorithm = ALLOWED_ALGORITHM_FIELDS - set(algorithm)
    if missing_algorithm:
        raise ConfigurationError("missing algorithm field(s): " + ", ".join(sorted(missing_algorithm)))
    if algorithm["name"] != "threshold":
        raise ConfigurationError("only the threshold algorithm is supported")
    if not isinstance(algorithm["threshold"], (int, float)) or isinstance(algorithm["threshold"], bool):
        raise ConfigurationError("threshold must be numeric")
    if algorithm["positive_label"] not in (0, 1):
        raise ConfigurationError("positive_label must be 0 or 1")
    if algorithm["positive_label"] != 1:
        raise ConfigurationError("contradictory algorithm setting: positive_label must be 1")
    return dict(config)


def validate_fixture(fixture: Mapping) -> list[dict]:
    if set(fixture) != {"schema", "simulated", "rows"}:
        raise ConfigurationError("fixture must contain schema, simulated, and rows only")
    if fixture["simulated"] is not True:
        raise ConfigurationError("fixture must explicitly be marked simulated")
    rows = fixture["rows"]
    if not isinstance(rows, list) or len(rows) != 8:
        raise ConfigurationError("fixture must contain exactly eight rows")

    expected_schema = {
        "record_id": "string",
        "group_id": "string",
        "x1": "integer",
        "x2": "integer",
        "label": "integer",
    }
    if fixture["schema"] != expected_schema:
        raise ConfigurationError("fixture schema is incompatible")

    for row in rows:
        if not isinstance(row, dict) or set(row) != set(expected_schema):
            raise ConfigurationError("row shape is incompatible")
        if not all(isinstance(row[name], str) for name in ("record_id", "group_id")):
            raise ConfigurationError("record_id and group_id must be strings")
        if not all(isinstance(row[name], int) and not isinstance(row[name], bool) for name in ("x1", "x2", "label")):
            raise ConfigurationError("x1, x2, and label must be integers")
        if row["label"] not in (0, 1):
            raise ConfigurationError("label must be 0 or 1")

    record_ids = [row["record_id"] for row in rows]
    group_ids = [row["group_id"] for row in rows]
    if len(record_ids) != len(set(record_ids)) or len(group_ids) != len(set(group_ids)):
        raise ConfigurationError("record_id and group_id values must be unique")
    return rows


def validate_split_stratification(config: Mapping, rows: Sequence[dict]) -> None:
    split_ids = config["split_ids"]
    all_fixture_ids = {row["record_id"] for row in rows}
    for split_name, ids in split_ids.items():
        unknown = set(ids) - all_fixture_ids
        if unknown:
            raise ConfigurationError("unknown " + split_name + " split ID(s): " + ", ".join(sorted(unknown)))
    if set().union(*(set(ids) for ids in split_ids.values())) != all_fixture_ids:
        raise ConfigurationError("split IDs must account for every fixture row exactly once")

    by_id = {row["record_id"]: row for row in rows}
    for split_name, ids in split_ids.items():
        labels = [by_id[value]["label"] for value in ids]
        if set(labels) != {0, 1}:
            raise ConfigurationError(split_name + " split must contain both classes")


def reconstruct(config_path: str | Path, fixture_path: str | Path) -> tuple[dict, list[dict], dict]:
    config = validate_config(load_json(config_path))
    fixture = load_json(fixture_path)
    rows = validate_fixture(fixture)
    validate_split_stratification(config, rows)
    return config, rows, fixture


def predict(rows: Iterable[dict], config: Mapping) -> list[dict]:
    threshold = config["algorithm"]["threshold"]
    positive_label = config["algorithm"]["positive_label"]
    predictions = []
    for row in rows:
        prediction = positive_label if row["x1"] >= threshold else 1 - positive_label
        predictions.append({"record_id": row["record_id"], "label": prediction})
    return predictions


def run(config_path: str | Path, fixture_path: str | Path) -> dict:
    config, rows, _ = reconstruct(config_path, fixture_path)
    by_id = {row["record_id"]: row for row in rows}

    split_predictions = {}
    actual_predictions = {}
    for split_name, ids in config["split_ids"].items():
        split_rows = [by_id[value] for value in ids]
        split_predictions[split_name] = predict(split_rows, config)
        actual_predictions.update({
            prediction["record_id"]: prediction["label"]
            for prediction in split_predictions[split_name]
        })

    return {
        "config": config,
        "split_predictions": split_predictions,
        "predictions": actual_predictions,
    }
