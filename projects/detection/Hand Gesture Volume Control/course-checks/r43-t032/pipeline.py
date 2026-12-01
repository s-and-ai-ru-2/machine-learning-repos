"""Deterministic group-isolated stratified split manifest for Hand Gesture Volume Control."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any


def build_split_manifest(
    rows: list[dict[str, Any]],
    seed: int = 43,
) -> dict[str, list[str]]:
    """Build deterministic train/val/test split preserving group_id isolation."""
    rng = random.Random(seed)
    groups_by_label: dict[int, list[str]] = defaultdict(list)
    recs_by_group: dict[str, list[str]] = defaultdict(list)

    for row in rows:
        gid = row["group_id"]
        recs_by_group[gid].append(row["record_id"])
        if gid not in groups_by_label[row["label"]]:
            groups_by_label[row["label"]].append(gid)

    manifest: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for label in sorted(groups_by_label):
        gids = sorted(groups_by_label[label])
        rng.shuffle(gids)
        n = len(gids)
        n_train = max(1, n // 2)
        n_val = max(1, (n - n_train) // 2)
        for gid in gids[:n_train]:
            manifest["train"].extend(recs_by_group[gid])
        for gid in gids[n_train : n_train + n_val]:
            manifest["val"].extend(recs_by_group[gid])
        for gid in gids[n_train + n_val :]:
            manifest["test"].extend(recs_by_group[gid])

    return {k: sorted(v) for k, v in manifest.items()}


def assert_no_group_leakage(rows: list[dict[str, Any]], manifest: dict[str, list[str]]) -> None:
    """Raise ValueError if any record_id or group_id appears in multiple splits."""
    rec_to_group = {r["record_id"]: r["group_id"] for r in rows}
    seen_recs: set[str] = set()
    seen_groups: set[str] = set()
    for split, rec_ids in manifest.items():
        split_groups: set[str] = set()
        for rid in rec_ids:
            if rid in seen_recs:
                raise ValueError(f"Record leakage: {rid} in {split}")
            seen_recs.add(rid)
            gid = rec_to_group[rid]
            if gid in seen_groups:
                raise ValueError(f"Group leakage: {gid} in {split}")
            split_groups.add(gid)
        seen_groups.update(split_groups)
