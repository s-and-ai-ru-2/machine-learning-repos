"""Unit tests for R43-T022 deterministic leakage-free split manifest."""

from __future__ import annotations

import json
import platform
import sys
import unittest
from pathlib import Path

from pipeline import (
    SplitLeakageError,
    create_split_manifest,
    load_fixture,
    validate_manifest_isolation,
)


class TestPreprocessingSplitManifest(unittest.TestCase):
    """Offline, CPU-only tests for leakage-free splitting."""

    def test_literal_synthetic_fixture_and_deterministic_manifest(self) -> None:
        fixture = load_fixture()
        self.assertFalse(fixture["is_real_dataset"])
        self.assertEqual(fixture["dataset_type"], "synthetic_pipeline_verification")
        rows = fixture["rows"]
        self.assertEqual(len(rows), 8)
        self.assertEqual([r["x1"] for r in rows], [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertTrue(all(r["x2"] == 1 for r in rows))
        self.assertEqual([r["label"] for r in rows], [0, 0, 0, 0, 1, 1, 1, 1])

        first = create_split_manifest(rows, seed=43022)
        second = create_split_manifest(rows, seed=43022)
        self.assertEqual(first, second)

        splits = first["splits"]
        self.assertEqual(
            splits,
            {
                "train": ["syn-001", "syn-003", "syn-005", "syn-007"],
                "validation": ["syn-004", "syn-008"],
                "test": ["syn-002", "syn-006"],
            },
        )
        all_ids = splits["train"] + splits["validation"] + splits["test"]
        self.assertEqual(len(all_ids), 8)
        self.assertEqual(len(set(all_ids)), 8)

    def test_overlapping_record_ids_rejected(self) -> None:
        rows = load_fixture()["rows"]
        bad_manifest = {
            "train": ["syn-001", "syn-002", "syn-005", "syn-006"],
            "validation": ["syn-001", "syn-003", "syn-007"],
            "test": ["syn-004", "syn-008"],
        }
        with self.assertRaises(SplitLeakageError):
            validate_manifest_isolation(rows, bad_manifest)

    def test_overlapping_group_ids_rejected(self) -> None:
        rows = load_fixture()["rows"]
        # syn-001 and syn-005 share grp-01; placing them in different splits must fail.
        bad_manifest = {
            "train": ["syn-001", "syn-002", "syn-006"],
            "validation": ["syn-005", "syn-003", "syn-007"],
            "test": ["syn-004", "syn-008"],
        }
        with self.assertRaises(SplitLeakageError):
            validate_manifest_isolation(rows, bad_manifest)

    def test_duplicate_input_record_id_rejected(self) -> None:
        rows = [dict(r) for r in load_fixture()["rows"]]
        rows[1]["record_id"] = rows[0]["record_id"]
        with self.assertRaises(SplitLeakageError):
            create_split_manifest(rows, seed=43022)

    def test_chronological_time_series_split_and_leakage_rejection(self) -> None:
        rows = [
            {"record_id": "t-1", "group_id": "g-1", "timestamp": 1, "label": 0},
            {"record_id": "t-2", "group_id": "g-2", "timestamp": 2, "label": 0},
            {"record_id": "t-3", "group_id": "g-3", "timestamp": 3, "label": 1},
            {"record_id": "t-4", "group_id": "g-4", "timestamp": 4, "label": 1},
        ]
        result = create_split_manifest(rows, time_key="timestamp")
        self.assertEqual(
            result["splits"],
            {"train": ["t-1", "t-2"], "validation": ["t-3"], "test": ["t-4"]},
        )
        non_chronological = {"train": ["t-1", "t-4"], "validation": ["t-2"], "test": ["t-3"]}
        with self.assertRaises(SplitLeakageError):
            validate_manifest_isolation(rows, non_chronological, time_key="timestamp")


def write_evidence_if_requested() -> None:
    """Helper to write work/R43-T022/verification_evidence.json when invoked directly."""
    repo_root = Path(__file__).resolve().parents[5]
    work_dir = repo_root / "work" / "R43-T022"
    work_dir.mkdir(parents=True, exist_ok=True)
    fixture = load_fixture()
    manifest = create_split_manifest(fixture["rows"], seed=43022)
    evidence = {
        "task_id": "R43-T022",
        "student": "Yatendra (2601010405)",
        "pipeline_verification_only": True,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "inputs": fixture,
        "expected_splits": {
            "train": ["syn-001", "syn-003", "syn-005", "syn-007"],
            "validation": ["syn-004", "syn-008"],
            "test": ["syn-002", "syn-006"],
        },
        "actual_manifest": manifest,
    }
    (work_dir / "verification_evidence.json").write_text(
        json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    write_evidence_if_requested()
    unittest.main()
