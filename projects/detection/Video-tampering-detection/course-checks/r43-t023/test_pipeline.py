"""Unit tests for R43-T023 majority-class baseline."""

from __future__ import annotations

import json
import platform
import sys
import unittest
from pathlib import Path

from pipeline import (
    MajorityClassBaseline,
    fixed_stratified_split,
    load_fixture,
)


class TestVideoTamperingBaseline(unittest.TestCase):
    """Offline, CPU-only tests for the majority-class baseline."""

    def test_literal_synthetic_fixture_and_held_out_evaluation(self) -> None:
        fixture = load_fixture()
        self.assertFalse(fixture["is_real_dataset"])
        rows = fixture["rows"]
        self.assertEqual(len(rows), 8)
        self.assertEqual([r["x1"] for r in rows], [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertTrue(all(r["x2"] == 1 for r in rows))
        self.assertEqual([r["label"] for r in rows], [0, 0, 0, 0, 1, 1, 1, 1])

        splits = fixed_stratified_split(rows)
        model = MajorityClassBaseline().fit(splits["train"])
        self.assertEqual(model.majority_label_, 0)

        val_metrics = model.evaluate_accuracy(splits["validation"])
        test_metrics = model.evaluate_accuracy(splits["test"])
        self.assertTrue(test_metrics["pipeline_verification_only"])
        self.assertEqual(val_metrics["predictions"], [0, 0])
        self.assertEqual(val_metrics["accuracy"], 0.5)
        self.assertEqual(test_metrics["predictions"], [0, 0])
        self.assertEqual(test_metrics["accuracy"], 0.5)

    def test_baseline_uses_only_training_labels(self) -> None:
        train_rows = [
            {"record_id": "tr-1", "group_id": "g1", "x1": 0, "x2": 1, "label": 1},
            {"record_id": "tr-2", "group_id": "g1", "x1": 1, "x2": 1, "label": 1},
            {"record_id": "tr-3", "group_id": "g2", "x1": 2, "x2": 1, "label": 0},
        ]
        # Held-out rows omit 'label' during predict() to prove labels are never read.
        held_out_unlabeled = [
            {"record_id": "te-1", "group_id": "g3", "x1": 3, "x2": 1},
            {"record_id": "te-2", "group_id": "g3", "x1": 4, "x2": 1},
        ]
        model = MajorityClassBaseline().fit(train_rows)
        self.assertEqual(model.majority_label_, 1)
        self.assertEqual(model.predict(held_out_unlabeled), [1, 1])

    def test_unfit_or_empty_or_overlapping_eval_fails(self) -> None:
        with self.assertRaises(RuntimeError):
            MajorityClassBaseline().predict([{"record_id": "x", "x1": 0, "x2": 1}])
        with self.assertRaises(ValueError):
            MajorityClassBaseline().fit([])
        rows = load_fixture()["rows"]
        splits = fixed_stratified_split(rows)
        model = MajorityClassBaseline().fit(splits["train"])
        with self.assertRaises(ValueError):
            model.evaluate_accuracy(splits["train"])


def write_evidence_if_requested() -> None:
    """Write work/R43-T023/verification_evidence.json when invoked directly."""
    repo_root = Path(__file__).resolve().parents[5]
    work_dir = repo_root / "work" / "R43-T023"
    work_dir.mkdir(parents=True, exist_ok=True)
    fixture = load_fixture()
    splits = fixed_stratified_split(fixture["rows"])
    model = MajorityClassBaseline().fit(splits["train"])
    evidence = {
        "task_id": "R43-T023",
        "student": "Yatendra (2601010405)",
        "pipeline_verification_only": True,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "inputs": fixture,
        "expected_test_accuracy": 0.5,
        "actual_validation": model.evaluate_accuracy(splits["validation"]),
        "actual_test": model.evaluate_accuracy(splits["test"]),
    }
    (work_dir / "verification_evidence.json").write_text(
        json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    write_evidence_if_requested()
    unittest.main()
