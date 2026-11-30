"""Unit tests for R43-T025 training-only numeric preprocessing."""

from __future__ import annotations

import json
import platform
import sys
import unittest
from pathlib import Path

from pipeline import (
    PreprocessingContractError,
    TrainingOnlyNumericPreprocessor,
    fixed_stratified_split,
    load_fixture,
)


class TestBloodGlucosePreprocessingContract(unittest.TestCase):
    """Offline, CPU-only tests for training-only numeric preprocessing."""

    def test_literal_fixture_output_values_dtype_and_shape(self) -> None:
        fixture = load_fixture()
        self.assertFalse(fixture["is_real_dataset"])
        rows = fixture["rows"]
        self.assertEqual(len(rows), 8)
        self.assertEqual([r["x1"] for r in rows], [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertTrue(all(r["x2"] == 1 for r in rows))
        self.assertEqual([r["label"] for r in rows], [0, 0, 0, 0, 1, 1, 1, 1])

        splits = fixed_stratified_split(rows)
        prep = TrainingOnlyNumericPreprocessor().fit(splits["train"])
        # Train x1 = [0, 1, 4, 5] -> mean = 2.5, std = sqrt((6.25+2.25+2.25+6.25)/4) = sqrt(4.25)
        self.assertAlmostEqual(prep.means_[0], 2.5, places=8)
        self.assertAlmostEqual(prep.means_[1], 1.0, places=8)
        self.assertAlmostEqual(prep.stds_[1], 1.0, places=8)

        test_out = prep.transform(splits["test"], check_held_out=True)
        self.assertEqual(test_out["dtype"], "float64")
        self.assertEqual(test_out["shape"], (2, 2))
        self.assertEqual(test_out["feature_order"], ["x1", "x2"])
        std_x1 = prep.stds_[0]
        expected_test = [
            [(3.0 - 2.5) / std_x1, 0.0],
            [(7.0 - 2.5) / std_x1, 0.0],
        ]
        for actual_row, exp_row in zip(test_out["values"], expected_test):
            self.assertAlmostEqual(actual_row[0], exp_row[0], places=8)
            self.assertAlmostEqual(actual_row[1], exp_row[1], places=8)

    def test_transform_cannot_fit_on_held_out_input(self) -> None:
        splits = fixed_stratified_split(load_fixture()["rows"])
        prep = TrainingOnlyNumericPreprocessor().fit(splits["train"])
        means_before = prep.means_
        stds_before = prep.stds_

        extreme_held_out = [
            {"record_id": "ext-1", "group_id": "g9", "x1": 10000.0, "x2": 999.0}
        ]
        _ = prep.transform(extreme_held_out, check_held_out=True)
        self.assertEqual(prep.means_, means_before)
        self.assertEqual(prep.stds_, stds_before)

    def test_contamination_feature_order_label_and_missing_policies_rejected(self) -> None:
        splits = fixed_stratified_split(load_fixture()["rows"])
        prep = TrainingOnlyNumericPreprocessor().fit(splits["train"])

        # Deliberate contamination fixture: training row passed to held-out transform.
        with self.assertRaises(PreprocessingContractError):
            prep.transform([splits["train"][0]], check_held_out=True)

        # Wrong feature order.
        with self.assertRaises(PreprocessingContractError):
            prep.transform(splits["test"], feature_order=["x2", "x1"], check_held_out=True)

        # Missing value rejected.
        with self.assertRaises(PreprocessingContractError):
            prep.transform(
                [{"record_id": "bad-1", "group_id": "g9", "x1": None, "x2": 1}],
                check_held_out=True,
            )

        # Invalid label rejected during fit.
        bad_train = [dict(r) for r in splits["train"]]
        bad_train[0]["label"] = 2
        with self.assertRaises(PreprocessingContractError):
            TrainingOnlyNumericPreprocessor().fit(bad_train)


def write_evidence_if_requested() -> None:
    """Write work/R43-T025/verification_evidence.json when invoked directly."""
    repo_root = Path(__file__).resolve().parents[5]
    work_dir = repo_root / "work" / "R43-T025"
    work_dir.mkdir(parents=True, exist_ok=True)
    fixture = load_fixture()
    splits = fixed_stratified_split(fixture["rows"])
    prep = TrainingOnlyNumericPreprocessor().fit(splits["train"])
    test_out = prep.transform(splits["test"], check_held_out=True)
    evidence = {
        "task_id": "R43-T025",
        "student": "Yatendra (2601010405)",
        "pipeline_verification_only": True,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "inputs": fixture,
        "fitted_means": list(prep.means_),
        "fitted_stds": list(prep.stds_),
        "actual_test_transform": test_out,
    }
    (work_dir / "verification_evidence.json").write_text(
        json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    write_evidence_if_requested()
    unittest.main()
