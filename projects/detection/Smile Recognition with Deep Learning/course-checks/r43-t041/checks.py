from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
from numbers import Real
from typing import Any


REQUIRED_FIELDS = ("record_id", "group_id", "x1", "x2", "label")


@dataclass(frozen=True)
class ValidationIssue:
    record_id: str
    field: str
    reason: str


def validate_records(records: Iterable[Any]) -> list[ValidationIssue]:
    """Report all schema violations without dropping or coercing records."""
    issues = []
    seen_ids = set()

    for row_number, record in enumerate(records, start=1):
        if not isinstance(record, Mapping):
            issues.append(
                ValidationIssue(f"<row:{row_number}>", "<record>", "must be an object")
            )
            continue

        raw_record_id = record.get("record_id")
        record_id = (
            raw_record_id
            if isinstance(raw_record_id, str) and raw_record_id.strip()
            else "<missing>"
        )
        if "record_id" not in record:
            issues.append(ValidationIssue(record_id, "record_id", "required field is missing"))
        elif record_id == "<missing>":
            issues.append(ValidationIssue(record_id, "record_id", "must be non-empty text"))
        elif record_id in seen_ids:
            issues.append(ValidationIssue(record_id, "record_id", "duplicate record ID"))
        else:
            seen_ids.add(record_id)

        for field in REQUIRED_FIELDS[1:]:
            if field not in record:
                issues.append(ValidationIssue(record_id, field, "required field is missing"))
                continue

            value = record[field]
            if field == "group_id":
                if not isinstance(value, str) or not value.strip():
                    issues.append(ValidationIssue(record_id, field, "must be non-empty text"))
            elif field in ("x1", "x2"):
                if isinstance(value, bool) or not isinstance(value, Real):
                    issues.append(ValidationIssue(record_id, field, "must be a numeric scalar"))
                elif not math.isfinite(float(value)):
                    issues.append(ValidationIssue(record_id, field, "must be finite"))
            elif type(value) is not int or value not in (0, 1):
                issues.append(ValidationIssue(record_id, field, "must be class label 0 or 1"))

    return issues


def validate_split_manifest(records, split):
    """Require every fixture record and group to appear in exactly one split."""
    if set(split) != {"train", "validation", "test"}:
        raise ValueError("split must contain train, validation, and test")

    rows_by_id = {row["record_id"]: row for row in records}
    assigned_ids = [record_id for ids in split.values() for record_id in ids]
    if len(assigned_ids) != len(set(assigned_ids)):
        raise ValueError("record IDs overlap between splits")
    if set(assigned_ids) != set(rows_by_id):
        raise ValueError("split must assign every fixture record exactly once")

    assigned_groups = {
        name: {rows_by_id[record_id]["group_id"] for record_id in ids}
        for name, ids in split.items()
    }
    names = ("train", "validation", "test")
    for index, name in enumerate(names):
        for other_name in names[index + 1 :]:
            if assigned_groups[name] & assigned_groups[other_name]:
                raise ValueError(f"group IDs overlap between {name} and {other_name}")