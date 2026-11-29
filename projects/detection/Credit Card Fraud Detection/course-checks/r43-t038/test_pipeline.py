import csv
import sys
import unittest
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from pipeline import (  # noqa: E402
    aggregate_errors,
    build_error_report,
    load_fixture,
    split_fixture,
    train_classifier,
)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load_fixture(BASE_DIR / "fixture.csv")
        cls.splits = split_fixture(cls.rows)
        cls.classifier = train_classifier(cls.splits["train"])
        cls.report = build_error_report(cls.rows, cls.classifier)

    def test_literal_fixture_contract(self):
        self.assertEqual(len(self.rows), 8)
        self.assertEqual(
            [row["record_id"] for row in self.rows],
            [f"ccf-{number:03d}" for number in range(1, 9)],
        )
        self.assertEqual([row["x1"] for row in self.rows], list(range(8)))
        self.assertEqual(
            [row["label"] for row in self.rows],
            [0, 0, 0, 0, 1, 1, 1, 1],
        )

    def test_fixed_stratified_split_is_explicit_and_complete(self):
        self.assertEqual(
            {name: len(rows) for name, rows in self.splits.items()},
            {"train": 4, "validation": 2, "test": 2},
        )
        self.assertEqual(
            {
                name: [row["record_id"] for row in rows]
                for name, rows in self.splits.items()
            },
            {
                "train": ["ccf-001", "ccf-004", "ccf-005", "ccf-008"],
                "validation": ["ccf-002", "ccf-007"],
                "test": ["ccf-003", "ccf-006"],
            },
        )
        all_ids = [
            str(row["record_id"])
            for split_rows in self.splits.values()
            for row in split_rows
        ]
        self.assertEqual(len(all_ids), 8)
        self.assertEqual(len(set(all_ids)), 8)
        for name, split_rows in self.splits.items():
            labels = {int(row["label"]) for row in split_rows}
            if name == "train":
                self.assertEqual(labels, {0, 1})
            else:
                self.assertEqual(labels, {0, 1})

    def test_injected_wrong_prediction_is_exact_and_visible(self):
        wrong_rows = [
            row for row in self.report
            if row["reason_category"] != "correct"
        ]
        self.assertEqual(len(wrong_rows), 1)
        self.assertEqual(wrong_rows[0]["record_id"], "ccf-006")
        self.assertEqual(wrong_rows[0]["expected_value"], 1)
        self.assertEqual(wrong_rows[0]["predicted_value"], 0)
        self.assertEqual(wrong_rows[0]["reason_category"], "false_negative")

        correct_rows = [
            row for row in self.report
            if row["record_id"] == "ccf-003"
        ]
        self.assertEqual(len(correct_rows), 1)
        self.assertEqual(correct_rows[0]["reason_category"], "correct")

    def test_aggregate_counts_match_detailed_rows(self):
        counts = aggregate_errors(self.report)
        self.assertEqual(counts["total_rows"], 8)
        self.assertEqual(counts["correct"], 7)
        self.assertEqual(counts["errors"], 1)
        self.assertEqual(counts["false_negative"], 1)
        self.assertEqual(counts["false_positive"], 0)
        self.assertEqual(
            counts["correct"] + counts["errors"],
            counts["total_rows"],
        )

    def test_expected_report_matches_csv_fixture_output(self):
        expected_path = BASE_DIR / "expected_error_report.csv"
        with expected_path.open("r", newline="", encoding="utf-8") as source:
            expected = list(csv.DictReader(source))
        actual = [
            {
                "record_id": str(row["record_id"]),
                "expected_value": str(row["expected_value"]),
                "predicted_value": str(row["predicted_value"]),
                "reason_category": str(row["reason_category"]),
            }
            for row in self.report
        ]
        self.assertEqual(actual, expected)

    def test_bad_fixture_schema_is_a_failure(self):
        bad_path = BASE_DIR / "bad_fixture.csv"
        bad_path.write_text(
            "record_id,x1,label\nccf-001,0,0\n",
            encoding="utf-8",
        )
        try:
            with self.assertRaises(ValueError):
                load_fixture(bad_path)
        finally:
            bad_path.unlink()

    def test_empty_train_split_is_a_failure(self):
        with self.assertRaises(ValueError):
            train_classifier([])

    def test_train_split_without_both_classes_is_a_failure(self):
        only_negative = [row for row in self.splits["train"] if row["label"] == 0]
        with self.assertRaises(ValueError):
            train_classifier(only_negative)


if __name__ == "__main__":
    unittest.main()
