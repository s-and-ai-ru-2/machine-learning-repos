"""Bounded, dependency-free CPU smoke pipeline for synthetic 4x4 images."""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SEED = 36036
MAX_SAMPLES = 32
MAX_EPOCHS = 1
MAX_UPDATE_STEPS = 20
PIXEL_SIDE = 4
SCHEMA_FIELDS = {"record_id", "group_id", "pixels", "label"}
FIXTURE_PATH = Path(__file__).with_name("fixtures.json")


@dataclass(frozen=True)
class RunResult:
    model_name: str
    seed: int
    sample_count: int
    split_sizes: dict[str, int]
    validation_loss: float
    test_loss: float
    test_predictions: tuple[int, ...]
    prediction_shape: tuple[int, ...]
    update_steps: int
    epochs: int
    device: str


def load_fixture(path: Path = FIXTURE_PATH) -> list[dict[str, Any]]:
    """Load the literal synthetic fixture from its JSON file."""
    with path.open(encoding="utf-8") as fixture_file:
        records = json.load(fixture_file)
    if not isinstance(records, list):
        raise ValueError("fixture must be a list of records")
    return records


def validate_records(records: list[dict[str, Any]]) -> None:
    if not records:
        raise ValueError("at least one record is required")
    if len(records) > MAX_SAMPLES:
        raise ValueError(f"sample count must not exceed {MAX_SAMPLES}")

    record_ids: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict) or set(record) != SCHEMA_FIELDS:
            raise ValueError(f"record {index} must have exactly {sorted(SCHEMA_FIELDS)}")
        record_id = record["record_id"]
        group_id = record["group_id"]
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError(f"record {index} has an invalid record_id")
        if record_id in record_ids:
            raise ValueError(f"duplicate record_id: {record_id}")
        record_ids.add(record_id)
        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError(f"record {record_id} has an invalid group_id")
        if type(record["label"]) is not int or record["label"] not in (0, 1):
            raise ValueError(f"record {record_id} label must be 0 or 1")

        pixels = record["pixels"]
        if (
            not isinstance(pixels, list)
            or len(pixels) != PIXEL_SIDE
            or any(not isinstance(row, list) or len(row) != PIXEL_SIDE for row in pixels)
        ):
            raise ValueError(f"record {record_id} pixels must have shape (4, 4)")
        if any(
            type(pixel) is not int or not 0 <= pixel <= 255
            for row in pixels
            for pixel in row
        ):
            raise ValueError(f"record {record_id} pixels must be integers in [0, 255]")


def split_by_group(
    records: list[dict[str, Any]], seed: int = SEED
) -> dict[str, list[dict[str, Any]]]:
    """Split whole groups per label so no group can leak between partitions."""
    validate_records(records)
    groups_by_label: dict[int, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for record in records:
        groups_by_label[record["label"]][record["group_id"]].append(record)

    rng = random.Random(seed)
    splits = {"train": [], "validation": [], "test": []}
    for label in sorted(groups_by_label):
        group_ids = sorted(groups_by_label[label])
        if len(group_ids) < 3:
            raise ValueError(f"label {label} needs at least three distinct groups")
        rng.shuffle(group_ids)
        for index, group_id in enumerate(group_ids):
            # Reserve one whole group per split; keep any remainder in training.
            split_name = ("train", "validation", "test")[index] if index < 3 else "train"
            splits[split_name].extend(groups_by_label[label][group_id])

    for split_records in splits.values():
        split_records.sort(key=lambda record: record["record_id"])
    split_groups = [
        {record["group_id"] for record in splits[name]}
        for name in ("train", "validation", "test")
    ]
    if (
        split_groups[0] & split_groups[1]
        or split_groups[0] & split_groups[2]
        or split_groups[1] & split_groups[2]
    ):
        raise ValueError("group leakage detected between splits")
    return splits


def _vector(record: dict[str, Any]) -> tuple[float, ...]:
    return tuple(pixel / 255.0 for row in record["pixels"] for pixel in row)


def _fit_centroids(
    train_records: list[dict[str, Any]],
) -> dict[int, tuple[float, ...]]:
    grouped_vectors: dict[int, list[tuple[float, ...]]] = defaultdict(list)
    for record in train_records:
        grouped_vectors[record["label"]].append(_vector(record))

    centroids = {}
    for label, vectors in grouped_vectors.items():
        centroids[label] = tuple(
            sum(vector[index] for vector in vectors) / len(vectors)
            for index in range(PIXEL_SIDE * PIXEL_SIDE)
        )
    if set(centroids) != {0, 1}:
        raise ValueError("training split must contain both labels 0 and 1")
    return centroids


def _predict_and_loss(
    records: list[dict[str, Any]], centroids: dict[int, tuple[float, ...]]
) -> tuple[tuple[int, ...], float]:
    predictions: list[int] = []
    squared_errors: list[float] = []
    for record in records:
        vector = _vector(record)
        distances = {
            label: sum((value - center) ** 2 for value, center in zip(vector, centroid))
            for label, centroid in centroids.items()
        }
        # Use the label as a stable tie-break when two centroids are equidistant.
        predictions.append(min(distances, key=lambda label: (distances[label], label)))
        squared_errors.append(distances[record["label"]] / len(vector))
    if not squared_errors:
        raise ValueError("evaluation split must not be empty")
    return tuple(predictions), sum(squared_errors) / len(squared_errors)


def run_pipeline(
    records: list[dict[str, Any]] | None = None, seed: int = SEED
) -> RunResult:
    """Run a nearest-centroid baseline; it uses CPU only and performs no updates."""
    records = load_fixture() if records is None else records
    splits = split_by_group(records, seed=seed)
    centroids = _fit_centroids(splits["train"])
    _, validation_loss = _predict_and_loss(splits["validation"], centroids)
    test_predictions, test_loss = _predict_and_loss(splits["test"], centroids)

    if not all(math.isfinite(value) for value in (validation_loss, test_loss)):
        raise ValueError("loss values must be finite")
    return RunResult(
        model_name="nearest-centroid baseline (no gradient updates)",
        seed=seed,
        sample_count=len(records),
        split_sizes={name: len(split_records) for name, split_records in splits.items()},
        validation_loss=validation_loss,
        test_loss=test_loss,
        test_predictions=test_predictions,
        prediction_shape=(len(test_predictions),),
        update_steps=0,
        epochs=0,
        device="cpu",
    )
