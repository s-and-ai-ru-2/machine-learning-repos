from dataclasses import dataclass
import math
from numbers import Real


SPLIT_NAMES = ("train", "validation", "test")
EXPECTED_LABELS = {0, 1}


@dataclass(frozen=True)
class TransformResult:
    values: tuple

    @property
    def shape(self):
        return (len(self.values), len(self.values[0]) if self.values else 0)

    @property
    def dtype(self):
        return "float64"


@dataclass(frozen=True)
class FittedPreprocessor:
    feature_names: tuple
    means: tuple

    def transform(self, records, feature_names):
        if tuple(feature_names) != self.feature_names:
            raise ValueError("feature order must match the fitted feature order")

        transformed = []
        for index, record in enumerate(records, start=1):
            if not isinstance(record, dict):
                raise ValueError(f"row {index}: record must be an object")
            if "label" in record and (type(record["label"]) is not int
                                      or record["label"] not in EXPECTED_LABELS):
                raise ValueError(f"row {index}: label must be integer 0 or 1")

            row_values = []
            for name, mean in zip(self.feature_names, self.means):
                if name not in record or record[name] is None:
                    raise ValueError(f"row {index}: {name} is missing")
                value = record[name]
                if isinstance(value, bool) or not isinstance(value, Real):
                    raise ValueError(f"row {index}: {name} must be numeric")
                if not math.isfinite(float(value)):
                    raise ValueError(f"row {index}: {name} must be finite")
                row_values.append(float(value) - mean)
            transformed.append(tuple(row_values))

        return TransformResult(tuple(transformed))


def fit_preprocessor(records, split, feature_names):
    """Fit feature means using only IDs listed in the training partition."""
    feature_names = tuple(feature_names)
    if not feature_names or len(set(feature_names)) != len(feature_names):
        raise ValueError("feature names must be non-empty and unique")
    if set(split) != set(SPLIT_NAMES):
        raise ValueError("split must contain train, validation, and test")

    rows_by_id = {}
    for row_number, record in enumerate(records, start=1):
        record_id = record.get("record_id") if isinstance(record, dict) else None
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError(f"row {row_number}: record_id must be non-empty text")
        if record_id in rows_by_id:
            raise ValueError(f"duplicate record_id: {record_id}")
        rows_by_id[record_id] = record

    assigned_ids = [record_id for name in SPLIT_NAMES for record_id in split[name]]
    if len(assigned_ids) != len(set(assigned_ids)):
        raise ValueError("record IDs overlap between splits")
    if set(assigned_ids) != set(rows_by_id):
        raise ValueError("split must assign every record exactly once")

    split_groups = {}
    for name in SPLIT_NAMES:
        groups = set()
        for record_id in split[name]:
            record = rows_by_id[record_id]
            group_id = record.get("group_id")
            if not isinstance(group_id, str) or not group_id.strip():
                raise ValueError(f"{record_id}: group_id must be non-empty text")
            groups.add(group_id)
        split_groups[name] = groups
    for index, name in enumerate(SPLIT_NAMES):
        for other_name in SPLIT_NAMES[index + 1 :]:
            if split_groups[name] & split_groups[other_name]:
                raise ValueError(f"group IDs overlap between {name} and {other_name}")

    for record_id, record in rows_by_id.items():
        if type(record.get("label")) is not int or record["label"] not in EXPECTED_LABELS:
            raise ValueError(f"{record_id}: label must be integer 0 or 1")

    training_records = [rows_by_id[record_id] for record_id in split["train"]]
    if not training_records:
        raise ValueError("training split must not be empty")
    if {record["label"] for record in training_records} != EXPECTED_LABELS:
        raise ValueError("training split must contain both labels 0 and 1")

    means = []
    for name in feature_names:
        values = []
        for record in training_records:
            if name not in record or record[name] is None:
                raise ValueError(f"{record['record_id']}: {name} is missing")
            value = record[name]
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{record['record_id']}: {name} must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"{record['record_id']}: {name} must be finite")
            values.append(float(value))
        means.append(sum(values) / len(values))

    return FittedPreprocessor(feature_names, tuple(means))