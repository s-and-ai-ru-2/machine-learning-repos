"""Small, offline classification interface for the R43-T039 synthetic check."""

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence


FIELDS = ("record_id", "group_id", "x1", "x2", "label")
SEED = 42
FIXTURE_PATH = Path(__file__).with_name("fixture.csv")
SPLIT_NAMES = ("train", "validation", "test")


@dataclass(frozen=True)
class ThresholdClassifier:
    threshold: float


def validate_records(records: Iterable[Mapping[str, object]]) -> List[Mapping[str, object]]:
    """Validate the fixed record schema and unique stable IDs."""
    validated = list(records)
    seen_ids = set()
    for index, record in enumerate(validated):
        missing = sorted(set(FIELDS) - record.keys())
        extra = sorted(record.keys() - set(FIELDS))
        if missing or extra:
            details = []
            if missing:
                details.append(f"missing fields: {', '.join(missing)}")
            if extra:
                details.append(f"unexpected fields: {', '.join(extra)}")
            raise ValueError(f"record {index} has unsupported schema ({'; '.join(details)})")
        record_id = record["record_id"]
        if not isinstance(record_id, str) or not record_id:
            raise ValueError(f"record {index} must have a non-empty record_id")
        if record_id in seen_ids:
            raise ValueError(f"duplicate record_id: {record_id}")
        seen_ids.add(record_id)
        if record["label"] not in (0, 1):
            raise ValueError(f"record {record_id} has unsupported binary label")
    return validated


def load_fixture() -> List[Dict[str, object]]:
    """Read the checked-in eight-row fixture without external dependencies."""
    with FIXTURE_PATH.open(newline="", encoding="utf-8") as fixture_file:
        reader = csv.DictReader(fixture_file)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"fixture columns must be exactly {FIELDS}")
        records = [
            {
                "record_id": row["record_id"],
                "group_id": row["group_id"],
                "x1": int(row["x1"]),
                "x2": int(row["x2"]),
                "label": int(row["label"]),
            }
            for row in reader
        ]
    return [dict(record) for record in validate_records(records)]


def stratified_group_split(
    records: Sequence[Mapping[str, object]], seed: int = SEED
) -> Dict[str, List[Mapping[str, object]]]:
    """Split the four paired groups into fixed 50/25/25 stratified partitions."""
    validated = validate_records(records)
    group_labels: Dict[object, set] = {}
    for record in validated:
        group_labels.setdefault(record["group_id"], set()).add(record["label"])
    if len(group_labels) != 4 or any(labels != {0, 1} for labels in group_labels.values()):
        raise ValueError("the fixture must contain four groups, each with one row per label")

    group_ids = sorted(group_labels)
    random.Random(seed).shuffle(group_ids)
    group_splits = {
        "train": set(group_ids[:2]),
        "validation": {group_ids[2]},
        "test": {group_ids[3]},
    }
    return {
        name: [record for record in validated if record["group_id"] in group_splits[name]]
        for name in SPLIT_NAMES
    }


def fit_classifier(
    training_records: Sequence[Mapping[str, object]],
) -> ThresholdClassifier:
    """Fit a one-feature decision threshold on the training partition only."""
    validated = validate_records(training_records)
    negatives = [record["x1"] for record in validated if record["label"] == 0]
    positives = [record["x1"] for record in validated if record["label"] == 1]
    if not negatives or not positives:
        raise ValueError("training records must contain both labels")
    return ThresholdClassifier((max(negatives) + min(positives)) / 2)


def predict_by_id(
    classifier: ThresholdClassifier,
    records: Sequence[Mapping[str, object]],
) -> Dict[str, int]:
    """Return predictions keyed by stable record ID for order-independent checks."""
    validated = validate_records(records)
    return {
        str(record["record_id"]): int(record["x1"] > classifier.threshold)
        for record in validated
    }
