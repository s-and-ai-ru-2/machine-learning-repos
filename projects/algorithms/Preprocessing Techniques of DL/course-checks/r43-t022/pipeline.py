"""Deterministic leakage-free split manifest for R43-T022.

All synthetic fixture results are for pipeline verification only and do not
represent real-world or clinical performance.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set


class SplitLeakageError(ValueError):
    """Raised when a split manifest violates record, group, or time isolation."""


def load_fixture(fixture_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the synthetic fixture JSON from disk."""
    path = fixture_path or (Path(__file__).resolve().parent / "fixture.json")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_manifest_isolation(
    records: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Sequence[str]],
    *,
    time_key: Optional[str] = None,
) -> None:
    """Verify train/validation/test record IDs, group IDs, and time ordering are leak-free."""
    required_splits = ("train", "validation", "test")
    for split_name in required_splits:
        if split_name not in manifest:
            raise SplitLeakageError(f"Missing required split '{split_name}' in manifest.")

    by_id: Dict[str, Mapping[str, Any]] = {}
    for row in records:
        rid = row.get("record_id")
        if not isinstance(rid, str) or not rid.strip():
            raise SplitLeakageError("Every record must have a non-empty string record_id.")
        if rid in by_id:
            raise SplitLeakageError(f"Duplicate record_id '{rid}' detected in input records.")
        by_id[rid] = row

    seen_ids: Set[str] = set()
    split_groups: Dict[str, Set[str]] = {}
    split_times: Dict[str, List[Any]] = {}

    for split_name in required_splits:
        ids = list(manifest[split_name])
        if len(ids) != len(set(ids)):
            raise SplitLeakageError(f"Duplicate record_id within split '{split_name}'.")
        groups: Set[str] = set()
        times: List[Any] = []
        for rid in ids:
            if rid not in by_id:
                raise SplitLeakageError(f"Unknown record_id '{rid}' in split '{split_name}'.")
            if rid in seen_ids:
                raise SplitLeakageError(f"Record '{rid}' appears in multiple splits.")
            seen_ids.add(rid)
            gid = by_id[rid].get("group_id")
            if not isinstance(gid, str) or not gid.strip():
                raise SplitLeakageError(f"Record '{rid}' is missing a valid group_id.")
            groups.add(gid)
            if time_key is not None:
                if time_key not in by_id[rid]:
                    raise SplitLeakageError(f"Record '{rid}' is missing time_key '{time_key}'.")
                times.append(by_id[rid][time_key])
        split_groups[split_name] = groups
        split_times[split_name] = times

    if seen_ids != set(by_id.keys()):
        missing = sorted(set(by_id.keys()) - seen_ids)
        raise SplitLeakageError(f"Manifest omitted records: {missing}")

    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = split_groups[left] & split_groups[right]
        if overlap:
            raise SplitLeakageError(
                f"Group leakage between '{left}' and '{right}': {sorted(overlap)}"
            )

    if time_key is not None:
        if split_times["train"] and split_times["validation"]:
            if max(split_times["train"]) > min(split_times["validation"]):
                raise SplitLeakageError("Chronological violation: train overlaps validation time.")
        if split_times["validation"] and split_times["test"]:
            if max(split_times["validation"]) > min(split_times["test"]):
                raise SplitLeakageError("Chronological violation: validation overlaps test time.")
        if split_times["train"] and split_times["test"]:
            if max(split_times["train"]) > min(split_times["test"]):
                raise SplitLeakageError("Chronological violation: train overlaps test time.")


def create_split_manifest(
    records: Sequence[Mapping[str, Any]],
    *,
    seed: int = 43022,
    time_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a deterministic, group-isolated (or chronological) train/validation/test manifest."""
    if len(records) < 3:
        raise SplitLeakageError("At least 3 records are required to form train/validation/test.")

    seen_ids: Set[str] = set()
    for row in records:
        rid = row.get("record_id")
        gid = row.get("group_id")
        if not isinstance(rid, str) or not rid.strip():
            raise SplitLeakageError("Every record must have a non-empty string record_id.")
        if rid in seen_ids:
            raise SplitLeakageError(f"Duplicate record_id '{rid}' cannot be split.")
        seen_ids.add(rid)
        if not isinstance(gid, str) or not gid.strip():
            raise SplitLeakageError(f"Record '{rid}' must have a non-empty string group_id.")

    if time_key is not None:
        ordered = sorted(records, key=lambda r: (r[time_key], r["record_id"]))
        n_total = len(ordered)
        n_train = max(1, int(round(n_total * 0.5)))
        n_val = max(1, (n_total - n_train) // 2)
        manifest = {
            "train": [r["record_id"] for r in ordered[:n_train]],
            "validation": [r["record_id"] for r in ordered[n_train : n_train + n_val]],
            "test": [r["record_id"] for r in ordered[n_train + n_val :]],
        }
    else:
        groups: Dict[str, List[Mapping[str, Any]]] = {}
        for row in records:
            groups.setdefault(row["group_id"], []).append(row)
        group_ids = sorted(groups.keys())
        if len(group_ids) < 3:
            raise SplitLeakageError("At least 3 distinct groups are required for isolated splits.")

        rng = random.Random(seed)
        shuffled = list(group_ids)
        rng.shuffle(shuffled)

        n_groups = len(shuffled)
        n_train_g = max(1, n_groups // 2)
        n_val_g = max(1, (n_groups - n_train_g) // 2)

        train_groups = shuffled[:n_train_g]
        val_groups = shuffled[n_train_g : n_train_g + n_val_g]
        test_groups = shuffled[n_train_g + n_val_g :]

        manifest = {
            "train": sorted(r["record_id"] for g in train_groups for r in groups[g]),
            "validation": sorted(r["record_id"] for g in val_groups for r in groups[g]),
            "test": sorted(r["record_id"] for g in test_groups for r in groups[g]),
        }

    validate_manifest_isolation(records, manifest, time_key=time_key)
    return {
        "pipeline_verification_only": True,
        "seed": seed,
        "time_key": time_key,
        "splits": manifest,
    }
