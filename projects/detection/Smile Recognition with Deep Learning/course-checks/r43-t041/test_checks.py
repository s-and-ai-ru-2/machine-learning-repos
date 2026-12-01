import json
from pathlib import Path
import unittest

from checks import validate_records, validate_split_manifest


HERE = Path(__file__).parent


def load_fixture():
    with (HERE / "fixture.json").open(encoding="utf-8") as fixture_file:
        return json.load(fixture_file)


class DataContractTests(unittest.TestCase):
    def test_literal_fixture_is_valid_and_split_is_isolated(self):
        fixture = load_fixture()
        self.assertEqual(len(fixture["rows"]), 8)
        self.assertEqual([row["x1"] for row in fixture["rows"]], list(range(8)))
        self.assertEqual([row["x2"] for row in fixture["rows"]], [1] * 8)
        self.assertEqual([row["label"] for row in fixture["rows"]], [0] * 4 + [1] * 4)
        self.assertEqual(validate_records(fixture["rows"]), [])
        validate_split_manifest(fixture["rows"], fixture["split"])

    def test_missing_identifier_is_reported(self):
        row = {"group_id": "g1", "x1": 0, "x2": 1, "label": 0}
        self.assertIn(
            ("<missing>", "record_id", "required field is missing"),
            [(issue.record_id, issue.field, issue.reason) for issue in validate_records([row])],
        )

    def test_text_and_tensor_values_are_not_coerced_to_numbers(self):
        row = {"record_id": "bad", "group_id": "g1", "x1": "1", "x2": [1], "label": 0}
        issues = validate_records([row])
        self.assertEqual(
            [(issue.field, issue.reason) for issue in issues],
            [("x1", "must be a numeric scalar"), ("x2", "must be a numeric scalar")],
        )

    def test_duplicate_record_ids_fail(self):
        row = {"record_id": "r1", "group_id": "g1", "x1": 0, "x2": 1, "label": 0}
        issues = validate_records([row, dict(row, group_id="g2")])
        self.assertIn(("r1", "record_id", "duplicate record ID"),
                      [(issue.record_id, issue.field, issue.reason) for issue in issues])

    def test_invalid_label_and_non_finite_number_fail(self):
        row = {"record_id": "bad", "group_id": "g1", "x1": float("nan"), "x2": 1, "label": 2}
        self.assertEqual(
            [(issue.field, issue.reason) for issue in validate_records([row])],
            [("x1", "must be finite"), ("label", "must be class label 0 or 1")],
        )

    def test_overlapping_record_or_group_splits_fail(self):
        fixture = load_fixture()
        split = dict(fixture["split"], validation=["r1", "r7"])
        with self.assertRaisesRegex(ValueError, "record IDs overlap"):
            validate_split_manifest(fixture["rows"], split)

        duplicate_group_rows = [dict(row) for row in fixture["rows"]]
        duplicate_group_rows[2]["group_id"] = "g1"
        with self.assertRaisesRegex(ValueError, "group IDs overlap"):
            validate_split_manifest(duplicate_group_rows, fixture["split"])


if __name__ == "__main__":
    unittest.main()