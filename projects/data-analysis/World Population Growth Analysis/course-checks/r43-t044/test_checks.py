import json
from pathlib import Path
import unittest

from checks import classification_metrics, mean_absolute_error


HERE = Path(__file__).parent


def load_fixture():
    with (HERE / "fixture.json").open(encoding="utf-8") as fixture_file:
        return json.load(fixture_file)


class MetricTests(unittest.TestCase):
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

    def test_macro_classification_precision_recall_example(self):
        result = classification_metrics([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertEqual(result["per_class"][1], {"precision": 0.5, "recall": 0.5})
        self.assertEqual(result["macro_precision"], 0.5)
        self.assertEqual(result["macro_recall"], 0.5)

    def test_zero_denominators_are_defined_as_zero(self):
        result = classification_metrics([1, 1, 0, 0], [0, 0, 0, 0])
        self.assertEqual(result["per_class"][1], {"precision": 0.0, "recall": 0.0})
        self.assertEqual(result["per_class"][0], {"precision": 0.5, "recall": 1.0})
        self.assertEqual(result["macro_precision"], 0.25)
        self.assertEqual(result["macro_recall"], 0.5)

    def test_regression_mae_example_and_invalid_lengths(self):
        self.assertAlmostEqual(mean_absolute_error([1, 2, 3], [1, 3, 2]), 2 / 3)
        with self.assertRaisesRegex(ValueError, "same nonzero length"):
            mean_absolute_error([1], [])
        with self.assertRaisesRegex(ValueError, "same nonzero length"):
            classification_metrics([], [])

    def test_undeclared_labels_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "declared labels"):
            classification_metrics([0, 2], [0, 0])


if __name__ == "__main__":
    unittest.main()