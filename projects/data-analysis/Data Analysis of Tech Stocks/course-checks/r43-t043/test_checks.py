import json
from pathlib import Path
import unittest

from checks import evaluate_majority_baseline, fit_majority_baseline


HERE = Path(__file__).parent


def load_fixture():
    with (HERE / "fixture.json").open(encoding="utf-8") as fixture_file:
        return json.load(fixture_file)


class MajorityBaselineTests(unittest.TestCase):
    def test_literal_fixture_and_stratified_split(self):
        fixture = load_fixture()
        rows = fixture["rows"]
        self.assertEqual(len(rows), 8)
        self.assertEqual([row["x1"] for row in rows], list(range(8)))
        self.assertEqual([row["x2"] for row in rows], [1] * 8)
        self.assertEqual([row["label"] for row in rows], [0] * 4 + [1] * 4)
        labels = {row["record_id"]: row["label"] for row in rows}
        for split_name in ("train", "validation", "test"):
            split_labels = [labels[record_id] for record_id in fixture["split"][split_name]]
            self.assertEqual(split_labels.count(0), split_labels.count(1))

    def test_training_tie_uses_lower_label_and_test_metric_is_held_out(self):
        fixture = load_fixture()
        result = evaluate_majority_baseline(fixture["rows"], fixture["split"])
        self.assertEqual(result["training_class_counts"], {0: 2, 1: 2})
        self.assertEqual(result["prediction"], 0)
        self.assertEqual(result["training_record_ids"], ["r1", "r2", "r5", "r6"])
        self.assertEqual(result["test_record_ids"], ["r4", "r8"])
        self.assertEqual(result["test_predictions"], [0, 0])
        self.assertEqual(result["test_accuracy"], 0.5)

    def test_fitting_rejects_empty_or_invalid_training_data(self):
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            fit_majority_baseline([])
        with self.assertRaisesRegex(ValueError, "labels must be integer"):
            fit_majority_baseline([{"label": "1"}])

    def test_holdout_labels_do_not_change_fitted_baseline(self):
        fixture = load_fixture()
        original = evaluate_majority_baseline(fixture["rows"], fixture["split"])
        altered_rows = [dict(row) for row in fixture["rows"]]
        for row in altered_rows:
            if row["record_id"] in fixture["split"]["test"]:
                row["label"] = 1

        altered = evaluate_majority_baseline(altered_rows, fixture["split"])
        self.assertEqual(altered["prediction"], original["prediction"])
        self.assertEqual(altered["training_class_counts"], original["training_class_counts"])
        self.assertEqual(altered["test_accuracy"], 0.0)


if __name__ == "__main__":
    unittest.main()