"""Unit tests for R43-T024 evaluation metric verification."""

from __future__ import annotations

import json
import platform
import sys
import unittest
from pathlib import Path

from pipeline import (
    binary_precision_recall_f1,
    fixed_group_split,
    load_fixture,
    predict_diagonal_threshold,
)


class TestHandwrittenDigitMetricContract(unittest.TestCase):
    """Offline, CPU-only tests for metric correctness and zero-denominator policy."""

    def test_concrete_classification_metric_reference_case(self) -> None:
        truth = [1, 1, 0, 0]
        prediction = [1, 0, 1, 0]
        metrics = binary_precision_recall_f1(truth, prediction, zero_division=0.0)
        self.assertEqual(metrics["averaging"], "binary")
        self.assertEqual(metrics["precision"], 0.5)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertEqual(metrics["f1"], 0.5)
        self.assertEqual(metrics["accuracy"], 0.5)

    def test_zero_denominator_behavior_explicit(self) -> None:
        # No positive predictions (tp=0, fp=0) -> precision denominator is 0.
        m_prec_zero = binary_precision_recall_f1([1, 1], [0, 0], zero_division=0.0)
        self.assertEqual(m_prec_zero["precision"], 0.0)
        self.assertEqual(m_prec_zero["recall"], 0.0)

        with self.assertRaises(ZeroDivisionError):
            binary_precision_recall_f1([1, 1], [0, 0], zero_division="raise")

        # No positive truths (tp=0, fn=0) -> recall denominator is 0.
        m_rec_zero = binary_precision_recall_f1([0, 0], [1, 0], zero_division=0.0)
        self.assertEqual(m_rec_zero["precision"], 0.0)
        self.assertEqual(m_rec_zero["recall"], 0.0)

        with self.assertRaises(ZeroDivisionError):
            binary_precision_recall_f1([0, 0], [1, 0], zero_division="raise")

    def test_synthetic_4x4_image_fixture_and_held_out_evaluation(self) -> None:
        fixture = load_fixture()
        self.assertFalse(fixture["is_real_dataset"])
        rows = fixture["rows"]
        self.assertEqual(len(rows), 6)
        self.assertEqual(len({r["record_id"] for r in rows}), 6)
        self.assertTrue(all(isinstance(r["group_id"], str) and r["group_id"] for r in rows))

        zeros = [r for r in rows if r["label"] == 0]
        diags = [r for r in rows if r["label"] == 1]
        self.assertEqual(len(zeros), 3)
        self.assertEqual(len(diags), 3)
        for r in zeros:
            self.assertEqual(r["pixels"], [[0] * 4 for _ in range(4)])
        for r in diags:
            expected_diag = [[255 if i == j else 0 for j in range(4)] for i in range(4)]
            self.assertEqual(r["pixels"], expected_diag)

        splits = fixed_group_split(rows)
        val_preds = predict_diagonal_threshold(splits["validation"])
        val_truth = [r["label"] for r in splits["validation"]]
        val_metrics = binary_precision_recall_f1(val_truth, val_preds, zero_division=0.0)
        self.assertEqual(val_metrics["precision"], 1.0)
        self.assertEqual(val_metrics["recall"], 1.0)

        test_preds = predict_diagonal_threshold(splits["test"])
        test_truth = [r["label"] for r in splits["test"]]
        test_metrics = binary_precision_recall_f1(test_truth, test_preds, zero_division=0.0)
        self.assertEqual(test_metrics["precision"], 1.0)
        self.assertEqual(test_metrics["recall"], 1.0)


def write_evidence_if_requested() -> None:
    """Write work/R43-T024/verification_evidence.json when invoked directly."""
    repo_root = Path(__file__).resolve().parents[5]
    work_dir = repo_root / "work" / "R43-T024"
    work_dir.mkdir(parents=True, exist_ok=True)
    fixture = load_fixture()
    splits = fixed_group_split(fixture["rows"])
    ref_metrics = binary_precision_recall_f1([1, 1, 0, 0], [1, 0, 1, 0], zero_division=0.0)
    test_preds = predict_diagonal_threshold(splits["test"])
    test_metrics = binary_precision_recall_f1(
        [r["label"] for r in splits["test"]], test_preds, zero_division=0.0
    )
    evidence = {
        "task_id": "R43-T024",
        "student": "Yatendra (2601010405)",
        "pipeline_verification_only": True,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "inputs": fixture,
        "expected_reference_case": {"truth": [1, 1, 0, 0], "prediction": [1, 0, 1, 0], "precision": 0.5, "recall": 0.5},
        "actual_reference_case": ref_metrics,
        "actual_test_metrics": test_metrics,
    }
    (work_dir / "verification_evidence.json").write_text(
        json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    write_evidence_if_requested()
    unittest.main()
