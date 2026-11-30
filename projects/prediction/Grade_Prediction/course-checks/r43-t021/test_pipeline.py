"""Unit tests for Grade Prediction dataset contract and synthetic pipeline check."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from pipeline import (  # noqa: E402
    DEFAULT_SEED,
    fixed_stratified_split,
    load_fixture,
    run_pipeline_verification,
    validate_schema,
)


class TestGradePredictionSchemaContract(unittest.TestCase):
    """Offline, CPU-only tests for schema validation and fixed stratified splits."""

    def setUp(self) -> None:
        self.payload = load_fixture()
        self.records = copy.deepcopy(self.payload["records"])

    def test_valid_synthetic_fixture_passes_and_matches_literal_values(self) -> None:
        self.assertTrue(self.payload["metadata"]["synthetic_only"])
        self.assertTrue(self.payload["metadata"]["not_real_dataset"])
        self.assertEqual(len(self.records), 8)
        self.assertEqual([r["x1"] for r in self.records], [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertEqual([r["x2"] for r in self.records], [1, 1, 1, 1, 1, 1, 1, 1])
        self.assertEqual([r["label"] for r in self.records], [0, 0, 0, 0, 1, 1, 1, 1])

        result = validate_schema(self.records)
        self.assertTrue(result.is_valid)
        self.assertEqual(result.total_records, 8)
        self.assertEqual(len(result.valid_records), 8)
        self.assertEqual(len(result.failures), 0)

    def test_fixed_stratified_split_is_deterministic_and_disjoint(self) -> None:
        splits_a = fixed_stratified_split(self.records, seed=DEFAULT_SEED)
        splits_b = fixed_stratified_split(self.records, seed=DEFAULT_SEED)
        self.assertEqual(splits_a, splits_b)

        train_ids = {r["record_id"] for r in splits_a["train"]}
        val_ids = {r["record_id"] for r in splits_a["validation"]}
        test_ids = {r["record_id"] for r in splits_a["test"]}

        self.assertEqual(len(train_ids), 4)
        self.assertEqual(len(val_ids), 2)
        self.assertEqual(len(test_ids), 2)
        self.assertTrue(train_ids.isdisjoint(val_ids))
        self.assertTrue(train_ids.isdisjoint(test_ids))
        self.assertTrue(val_ids.isdisjoint(test_ids))
        self.assertEqual(train_ids | val_ids | test_ids, {f"syn-00{i}" for i in range(1, 9)})

        for split_name in ("train", "validation", "test"):
            labels = [r["label"] for r in splits_a[split_name]]
            self.assertEqual(labels.count(0), labels.count(1))

    def test_missing_record_id_and_group_id_fail_without_silent_drop(self) -> None:
        bad_records = copy.deepcopy(self.records)
        del bad_records[1]["record_id"]
        bad_records[2]["group_id"] = "   "

        result = validate_schema(bad_records)
        self.assertFalse(result.is_valid)
        self.assertEqual(result.total_records, 8)
        self.assertEqual(len(result.valid_records), 6)
        self.assertEqual(len(result.failures), 2)

        first, second = result.failures
        self.assertEqual(first.record_id, "<missing>@row_1")
        self.assertEqual(first.field, "record_id")
        self.assertIn("missing", first.reason)

        self.assertEqual(second.record_id, "syn-003")
        self.assertEqual(second.field, "group_id")
        self.assertIn("whitespace", second.reason)

    def test_malformed_numeric_text_and_tensor_data_fail_with_reasons(self) -> None:
        bad_records = copy.deepcopy(self.records)
        bad_records[0]["x1"] = "invalid_text"
        bad_records[1]["x2"] = [1.0, 2.0]  # tensor / sequence instead of scalar
        bad_records[2]["x1"] = float("nan")
        bad_records[3]["label"] = [0, 1]  # tensor / sequence instead of scalar int
        bad_records[4]["label"] = "1"  # text instead of int
        bad_records[5]["x2"] = True  # boolean instead of numeric

        result = validate_schema(bad_records)
        self.assertFalse(result.is_valid)
        self.assertEqual(result.total_records, 8)
        self.assertEqual(len(result.valid_records), 2)
        self.assertEqual(len(result.failures), 6)

        failure_map = {(f.record_id, f.field): f.reason for f in result.failures}
        self.assertIn("text", failure_map[("syn-001", "x1")])
        self.assertIn("tensor", failure_map[("syn-002", "x2")])
        self.assertIn("non-finite", failure_map[("syn-003", "x1")])
        self.assertIn("tensor", failure_map[("syn-004", "label")])
        self.assertIn("text", failure_map[("syn-005", "label")])
        self.assertIn("boolean", failure_map[("syn-006", "x2")])

    def test_duplicate_record_id_fails_without_silent_drop(self) -> None:
        bad_records = copy.deepcopy(self.records)
        bad_records[6]["record_id"] = "syn-001"

        result = validate_schema(bad_records)
        self.assertFalse(result.is_valid)
        self.assertEqual(result.total_records, 8)
        self.assertEqual(len(result.valid_records), 7)
        self.assertEqual(len(result.failures), 1)

        failure = result.failures[0]
        self.assertEqual(failure.record_id, "syn-001")
        self.assertEqual(failure.field, "record_id")
        self.assertEqual(failure.row_index, 6)
        self.assertIn("duplicate record_id", failure.reason)

    def test_pipeline_verification_concrete_expected_result(self) -> None:
        summary = run_pipeline_verification(seed=DEFAULT_SEED)
        self.assertEqual(summary["verification_scope"], "synthetic_pipeline_verification_only")
        self.assertTrue(summary["not_real_world_performance"])
        self.assertTrue(summary["validation_passed"])
        self.assertEqual(summary["total_records"], 8)
        self.assertEqual(summary["threshold_x1"], 3.5)
        self.assertEqual(
            summary["split_accuracy"],
            {"train": 1.0, "validation": 1.0, "test": 1.0},
        )


if __name__ == "__main__":
    unittest.main()
