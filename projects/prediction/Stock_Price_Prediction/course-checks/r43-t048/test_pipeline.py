"""Unit tests for Stock Price Prediction Error Analysis Report Pipeline.

Task ID: R43-T048
Student: Antriksh (Enrollment: 2601010048)
Repository: machine-learning-repos
Project: Stock Price Prediction
"""

import unittest
from typing import Any, Dict, List

from pipeline import (
    DEFAULT_INJECTED_ERROR_ID,
    generate_error_report,
    load_fixture,
    run_pipeline,
    validate_records,
)


class TestErrorAnalysisReport(unittest.TestCase):
    """Test suite for error analysis report generation and validation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture_rows = load_fixture()

    def test_fixture_exact_values(self) -> None:
        """Verify fixture contains exactly 8 rows with required values."""
        self.assertEqual(len(self.fixture_rows), 8)
        self.assertEqual([r["x1"] for r in self.fixture_rows], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        self.assertEqual([r["x2"] for r in self.fixture_rows], [1.0] * 8)
        self.assertEqual([r["label"] for r in self.fixture_rows], [0, 0, 0, 0, 1, 1, 1, 1])

    def test_report_generation_and_injected_error(self) -> None:
        """Verify report generates with injected error at rec_004."""
        res = run_pipeline(injected_error_id="rec_004")
        self.assertEqual(res["status"], "SUCCESS")

        detailed = res["detailed_errors"]
        error_rids = [e["record_id"] for e in detailed]
        self.assertIn("rec_004", error_rids)

        injected = next(e for e in detailed if e["record_id"] == "rec_004")
        self.assertEqual(injected["expected"], 0)
        self.assertEqual(injected["predicted"], 1)
        self.assertEqual(injected["reason_category"], "injected_test_error")

    def test_correct_records_excluded_from_detailed_errors(self) -> None:
        """Verify correctly predicted observations are strictly excluded from detailed error list."""
        res = run_pipeline(injected_error_id="rec_004")
        detailed_rids = {e["record_id"] for e in res["detailed_errors"]}

        for r in self.fixture_rows:
            rid = r["record_id"]
            if res["predictions"][rid] == r["label"]:
                self.assertNotIn(rid, detailed_rids)

    def test_aggregate_counts_match_detailed_rows(self) -> None:
        """Verify summary counts match detailed error rows exactly."""
        res = run_pipeline(injected_error_id="rec_004")
        summary = res["summary"]
        detailed = res["detailed_errors"]

        self.assertEqual(summary["total_records"], 8)
        self.assertEqual(summary["error_count"], len(detailed))
        self.assertEqual(summary["total_records"], summary["correct_count"] + summary["error_count"])

        category_sum = sum(summary["errors_by_category"].values())
        self.assertEqual(summary["error_count"], category_sum)

    def test_reproducibility(self) -> None:
        """Verify error analysis report is deterministic across multiple runs."""
        res_a = run_pipeline(seed=42, injected_error_id="rec_004")
        res_b = run_pipeline(seed=42, injected_error_id="rec_004")

        self.assertEqual(res_a["summary"], res_b["summary"])
        self.assertEqual(res_a["detailed_errors"], res_b["detailed_errors"])
        self.assertEqual(res_a["predictions"], res_b["predictions"])

    def test_invalid_input_handling(self) -> None:
        """Verify corrupt records or missing predictions raise ValueError."""
        # Missing column
        bad_rec: List[Dict[str, Any]] = [{"x1": 0.0, "x2": 1.0, "label": 0}]
        with self.assertRaises(ValueError):
            validate_records(bad_rec)

        # Duplicate ID
        dup_rec: List[Dict[str, Any]] = [
            {"record_id": "r1", "group_id": "g1", "x1": 0.0, "x2": 1.0, "label": 0},
            {"record_id": "r1", "group_id": "g2", "x1": 1.0, "x2": 1.0, "label": 0},
        ]
        with self.assertRaises(ValueError):
            validate_records(dup_rec)

        # Missing prediction in generate_error_report
        with self.assertRaises(ValueError):
            generate_error_report(records=self.fixture_rows, predictions={"rec_001": 0})


if __name__ == "__main__":
    unittest.main()
