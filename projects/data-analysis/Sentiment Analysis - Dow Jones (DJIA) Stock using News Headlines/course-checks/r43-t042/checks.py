from collections.abc import Mapping
from datetime import datetime


SPLIT_IDS = {
    "train": ("t1", "t2", "t3", "t4"),
    "validation": ("t5",),
    "test": ("t6",),
}
SPLIT_NAMES = ("train", "validation", "test")
ISOLATION_FIELDS = ("group_id", "user_id")


def build_split_manifest(records):
    """Return the fixed assignment for this fixture; reject a changed corpus."""
    record_ids = [record.get("record_id") for record in records]
    if len(record_ids) != len(set(record_ids)):
        raise ValueError("record IDs must be unique")
    if set(record_ids) != {record_id for ids in SPLIT_IDS.values() for record_id in ids}:
        raise ValueError("records do not match the fixed t1-t6 fixture")
    manifest = {name: list(SPLIT_IDS[name]) for name in SPLIT_NAMES}
    validate_manifest(records, manifest)
    return manifest


def validate_manifest(records, manifest):
    if set(manifest) != set(SPLIT_NAMES):
        raise ValueError("manifest must contain train, validation, and test")

    record_ids = [record.get("record_id") for record in records]
    if len(record_ids) != len(set(record_ids)):
        raise ValueError("record IDs must be unique")
    assigned_ids = [record_id for name in SPLIT_NAMES for record_id in manifest[name]]
    if len(assigned_ids) != len(set(assigned_ids)):
        raise ValueError("record IDs overlap between splits")
    if set(assigned_ids) != set(record_ids):
        raise ValueError("every record must be assigned exactly once")

    rows_by_id = {record["record_id"]: record for record in records}
    for field in ISOLATION_FIELDS:
        if any(field in row and row[field] is not None for row in records):
            split_values = {
                name: {
                    rows_by_id[record_id][field]
                    for record_id in manifest[name]
                    if rows_by_id[record_id].get(field) is not None
                }
                for name in SPLIT_NAMES
            }
            for index, name in enumerate(SPLIT_NAMES):
                for other_name in SPLIT_NAMES[index + 1 :]:
                    if split_values[name] & split_values[other_name]:
                        raise ValueError(f"{field} values overlap between {name} and {other_name}")

    has_timestamps = ["timestamp" in row for row in records]
    if any(has_timestamps) and not all(has_timestamps):
        raise ValueError("timestamp must be present on every record or none")
    if all(has_timestamps) and records:
        timestamps = {
            name: [datetime.fromisoformat(rows_by_id[record_id]["timestamp"]) for record_id in manifest[name]]
            for name in SPLIT_NAMES
        }
        if not (max(timestamps["train"]) <= min(timestamps["validation"])
                and max(timestamps["validation"]) <= min(timestamps["test"])):
            raise ValueError("timestamp splits must be chronological")