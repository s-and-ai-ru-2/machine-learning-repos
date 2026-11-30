"""Unit tests for Bounded CPU Smoke Run Classification Pipeline.

Task ID: R43-T046
Student: Antriksh (Enrollment: 2601010048)
Repository: machine-learning-repos
Project: ParkingSpaceDetector
"""

import math
import os
import unittest
from typing import Any, Dict, List

import numpy as np

from pipeline import (
    DEFAULT_RANDOM_SEED,
    MAX_ALLOWED_EPOCHS,
    MAX_ALLOWED_SAMPLES,
    MAX_ALLOWED_STEPS,
    REQUIRED_SCHEMA,
    TinyLogisticRegression,
    load_fixture,
    run_pipeline,
    split_data,
    validate_fixture,
)


class TestSmokeRunPipeline(unittest.TestCase):
    """Test suite for the bounded CPU smoke run classification pipeline."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load fixture records once for all tests."""
        cls.fixture_rows = load_fixture()

    def test_pipeline_run_success(self) -> None:
        """Verify standard pipeline execution succeeds and returns expected keys."""
        results = run_pipeline()
        self.assertEqual(results["status"], "SUCCESS")
        self.assertEqual(results["task_id"], "R43-T046")
        self.assertEqual(results["sample_count"], 8)
        self.assertIn("metrics", results)
        self.assertIn("predictions", results)
        self.assertIn("model_parameters", results)

    def test_synthetic_fixture_exact_values(self) -> None:
        """Verify the synthetic fixture matches the exact required values."""
        self.assertEqual(len(self.fixture_rows), 8)

        expected_x1 = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        expected_x2 = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        expected_labels = [0, 0, 0, 0, 1, 1, 1, 1]

        actual_x1 = [r["x1"] for r in self.fixture_rows]
        actual_x2 = [r["x2"] for r in self.fixture_rows]
        actual_labels = [r["label"] for r in self.fixture_rows]

        self.assertEqual(actual_x1, expected_x1)
        self.assertEqual(actual_x2, expected_x2)
        self.assertEqual(actual_labels, expected_labels)

        # Check required schema
        for row in self.fixture_rows:
            for col in REQUIRED_SCHEMA:
                self.assertIn(col, row)

    def test_prediction_shapes(self) -> None:
        """Verify prediction arrays strictly adhere to expected shapes."""
        results = run_pipeline()
        preds = results["predictions"]

        # Train: 4 samples
        self.assertEqual(len(preds["train_pred_labels"]), 4)
        self.assertEqual(len(preds["train_pred_probs"]), 4)

        # Val: 2 samples
        self.assertEqual(len(preds["val_pred_labels"]), 2)
        self.assertEqual(len(preds["val_pred_probs"]), 2)

        # Test: 2 samples
        self.assertEqual(len(preds["test_pred_labels"]), 2)
        self.assertEqual(len(preds["test_pred_probs"]), 2)

    def test_finite_outputs_and_loss(self) -> None:
        """Verify all outputs, metrics, and parameters are finite and non-NaN."""
        results = run_pipeline()
        metrics = results["metrics"]

        # Check losses
        for metric_name in ("train_loss", "val_loss", "test_loss"):
            val = metrics[metric_name]
            self.assertTrue(math.isfinite(val), f"{metric_name} is not finite: {val}")
            self.assertFalse(math.isnan(val), f"{metric_name} is NaN")
            self.assertGreaterEqual(val, 0.0)

        # Check predicted probabilities in [0, 1]
        for prob_list in (
            results["predictions"]["train_pred_probs"],
            results["predictions"]["val_pred_probs"],
            results["predictions"]["test_pred_probs"],
        ):
            for p in prob_list:
                self.assertTrue(math.isfinite(p))
                self.assertGreaterEqual(p, 0.0)
                self.assertLessEqual(p, 1.0)

        # Check model weights
        for w in results["model_parameters"]["weights"]:
            self.assertTrue(math.isfinite(w))
        self.assertTrue(math.isfinite(results["model_parameters"]["bias"]))

    def test_reproducibility(self) -> None:
        """Verify pipeline execution is strictly deterministic for identical random seeds."""
        res_a = run_pipeline(seed=42)
        res_b = run_pipeline(seed=42)

        self.assertEqual(
            res_a["model_parameters"]["weights"],
            res_b["model_parameters"]["weights"],
        )
        self.assertEqual(
            res_a["model_parameters"]["bias"],
            res_b["model_parameters"]["bias"],
        )
        self.assertEqual(
            res_a["metrics"]["train_loss"],
            res_b["metrics"]["train_loss"],
        )
        self.assertEqual(
            res_a["metrics"]["test_loss"],
            res_b["metrics"]["test_loss"],
        )
        self.assertEqual(
            res_a["predictions"]["test_pred_labels"],
            res_b["predictions"]["test_pred_labels"],
        )

    def test_split_separation_and_no_leakage(self) -> None:
        """Verify explicit train/val/test separation with zero record or group leakage."""
        train_rows, val_rows, test_rows = split_data(self.fixture_rows)

        train_rec = {r["record_id"] for r in train_rows}
        val_rec = {r["record_id"] for r in val_rows}
        test_rec = {r["record_id"] for r in test_rows}

        # Assert no record overlap
        self.assertTrue(train_rec.isdisjoint(val_rec))
        self.assertTrue(train_rec.isdisjoint(test_rec))
        self.assertTrue(val_rec.isdisjoint(test_rec))

        train_grp = {r["group_id"] for r in train_rows}
        val_grp = {r["group_id"] for r in val_rows}
        test_grp = {r["group_id"] for r in test_rows}

        # Assert no group overlap
        self.assertTrue(train_grp.isdisjoint(val_grp))
        self.assertTrue(train_grp.isdisjoint(test_grp))
        self.assertTrue(val_grp.isdisjoint(test_grp))

    def test_stratified_split_balance(self) -> None:
        """Verify each partition contains both classes (stratified balance)."""
        train_rows, val_rows, test_rows = split_data(self.fixture_rows)

        train_labels = [r["label"] for r in train_rows]
        val_labels = [r["label"] for r in val_rows]
        test_labels = [r["label"] for r in test_rows]

        # 4 train samples: 2 zeros, 2 ones
        self.assertEqual(train_labels.count(0), 2)
        self.assertEqual(train_labels.count(1), 2)

        # 2 val samples: 1 zero, 1 one
        self.assertEqual(val_labels.count(0), 1)
        self.assertEqual(val_labels.count(1), 1)

        # 2 test samples: 1 zero, 1 one
        self.assertEqual(test_labels.count(0), 1)
        self.assertEqual(test_labels.count(1), 1)

    def test_execution_stays_within_limits(self) -> None:
        """Verify sample count, training epochs, and step counts respect bounded limits."""
        results = run_pipeline()

        # Max 32 samples requirement
        self.assertLessEqual(results["sample_count"], MAX_ALLOWED_SAMPLES)
        self.assertEqual(results["sample_count"], 8)

        # Max 1 epoch / 20 steps
        self.assertLessEqual(results["training_steps_recorded"], MAX_ALLOWED_STEPS)
        self.assertEqual(results["training_steps_recorded"], 4)
        self.assertEqual(len(results["step_loss_history"]), 4)

        # CPU only
        self.assertTrue(results["limits"]["cpu_only"])

    def test_invalid_input_handling(self) -> None:
        """Verify that improper fixtures or exceeding limits raise descriptive ValueErrors."""
        # Missing required schema column
        invalid_missing_col: List[Dict[str, Any]] = [
            {"group_id": "g1", "x1": 0.0, "x2": 1.0, "label": 0}
        ]
        with self.assertRaises(ValueError):
            validate_fixture(invalid_missing_col)

        # Non-binary label
        invalid_label = [
            {"record_id": f"r{i}", "group_id": f"g{i}", "x1": float(i), "x2": 1.0, "label": 2}
            for i in range(8)
        ]
        with self.assertRaises(ValueError):
            validate_fixture(invalid_label)

        # Non-finite feature value
        invalid_nonfinite = [
            {"record_id": f"r{i}", "group_id": f"g{i}", "x1": float(i) if i != 0 else float("nan"), "x2": 1.0, "label": 0}
            for i in range(8)
        ]
        with self.assertRaises(ValueError):
            validate_fixture(invalid_nonfinite)

        # Wrong row count (!= 8)
        wrong_count = [
            {"record_id": f"r{i}", "group_id": f"g{i}", "x1": float(i), "x2": 1.0, "label": 0}
            for i in range(5)
        ]
        with self.assertRaises(ValueError):
            validate_fixture(wrong_count)

        # Exceeding epoch budget (> 1)
        with self.assertRaises(ValueError):
            run_pipeline(max_epochs=2)

        # Exceeding step budget (> 20)
        with self.assertRaises(ValueError):
            run_pipeline(max_steps=25)

    def test_partition_leakage_detection(self) -> None:
        """Verify split_data detects and rejects partition leakage."""
        leaky_rows = [
            {"record_id": "r1", "group_id": "g1", "x1": 0, "x2": 1, "label": 0, "split": "train"},
            {"record_id": "r1", "group_id": "g2", "x1": 1, "x2": 1, "label": 0, "split": "val"},  # duplicate r1
            {"record_id": "r3", "group_id": "g3", "x1": 2, "x2": 1, "label": 1, "split": "test"},
        ]
        with self.assertRaises(ValueError):
            split_data(leaky_rows)


if __name__ == "__main__":
    unittest.main()
