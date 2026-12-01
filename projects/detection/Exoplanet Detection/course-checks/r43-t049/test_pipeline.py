"""Unit tests for Exoplanet Detection Input Perturbation Robustness Pipeline.

Task ID: R43-T049
Student: Antriksh (Enrollment: 2601010048)
Repository: machine-learning-repos
Project: Exoplanet Detection
"""

import copy
import unittest
from typing import Any, Dict, List

from pipeline import (
    RobustnessError,
    TinyLogisticRegression,
    load_fixture,
    predict_by_record_id,
    run_pipeline,
    test_order_invariance,
    validate_records,
)


class TestInputPerturbationRobustness(unittest.TestCase):
    """Test suite validating record-order invariance and unsupported input rejection."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture_rows = load_fixture()
        # Train baseline model
        train_rows = cls.fixture_rows[:4]
        import numpy as np

        X_train = np.array([[float(r["x1"]), float(r["x2"])] for r in train_rows], dtype=np.float64)
        y_train = np.array([int(r["label"]) for r in train_rows], dtype=np.int64)
        cls.model = TinyLogisticRegression(seed=42).fit(X_train, y_train)

    def test_fixture_exact_values(self) -> None:
        """Verify fixture contains exactly 8 rows with required values."""
        self.assertEqual(len(self.fixture_rows), 8)
        self.assertEqual([r["x1"] for r in self.fixture_rows], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        self.assertEqual([r["x2"] for r in self.fixture_rows], [1.0] * 8)
        self.assertEqual([r["label"] for r in self.fixture_rows], [0, 0, 0, 0, 1, 1, 1, 1])

    def test_record_order_invariance(self) -> None:
        """Verify predictions are identical before and after record permutation when aligned by ID."""
        result = test_order_invariance(self.fixture_rows, self.model, permutation_seed=777)
        self.assertEqual(result["status"], "PASS")
        self.assertTrue(result["is_invariant"])
        self.assertEqual(len(result["mismatches"]), 0)

        # Confirm permutation actually reordered the records
        self.assertNotEqual(result["original_order"], result["permuted_order"])

    def test_reverse_order_invariance(self) -> None:
        """Verify exact reverse ordering produces identical ID-aligned predictions."""
        preds_orig = predict_by_record_id(self.fixture_rows, self.model)
        reversed_rows = list(reversed(self.fixture_rows))
        preds_rev = predict_by_record_id(reversed_rows, self.model)

        for rid in preds_orig:
            self.assertEqual(
                preds_orig[rid]["predicted_label"],
                preds_rev[rid]["predicted_label"],
            )
            self.assertAlmostEqual(
                preds_orig[rid]["predicted_proba"],
                preds_rev[rid]["predicted_proba"],
                places=9,
            )

    def test_reject_unsupported_inputs(self) -> None:
        """Verify that missing fields, duplicates, or non-finite values are rejected."""
        # Missing feature x1
        missing_feat = [{"record_id": "r1", "x2": 1.0}]
        with self.assertRaises(RobustnessError):
            validate_records(missing_feat)

        # Missing record_id
        missing_id = [{"x1": 0.0, "x2": 1.0}]
        with self.assertRaises(RobustnessError):
            validate_records(missing_id)

        # Duplicate record_id
        dup_ids = [
            {"record_id": "r1", "x1": 0.0, "x2": 1.0},
            {"record_id": "r1", "x1": 1.0, "x2": 1.0},
        ]
        with self.assertRaises(RobustnessError):
            validate_records(dup_ids)

        # Non-finite value
        nan_val = [{"record_id": "r1", "x1": float("nan"), "x2": 1.0}]
        with self.assertRaises(RobustnessError):
            validate_records(nan_val)

        # Empty record list
        with self.assertRaises(RobustnessError):
            validate_records([])

    def test_reproducibility(self) -> None:
        """Verify robustness run produces identical results across runs."""
        res1 = run_pipeline(seed=42, permutation_seed=123)
        res2 = run_pipeline(seed=42, permutation_seed=123)

        self.assertEqual(res1["invariance_check"], res2["invariance_check"])


if __name__ == "__main__":
    unittest.main()
