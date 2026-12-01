"""Unit tests for R43-T034 evaluation metrics."""

import json
import unittest
from pathlib import Path

from pipeline import binary_classification_metrics

FIXTURE_PATH = Path(__file__).parent / "fixture.json"


class TestEvaluationMetrics(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))["rows"]
        self.y_true = [r["label"] for r in self.rows]

    def test_perfect_predictions(self) -> None:
        m = binary_classification_metrics(self.y_true, self.y_true)
        self.assertEqual(m, {"accuracy": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0, "macro_f1": 1.0})

    def test_all_zero_predictions_zero_denominator(self) -> None:
        preds = [0] * len(self.y_true)
        m = binary_classification_metrics(self.y_true, preds, zero_division=0.0)
        self.assertAlmostEqual(m["accuracy"], 0.5)
        self.assertEqual(m["precision"], 0.0)
        self.assertEqual(m["recall"], 0.0)
        self.assertEqual(m["f1"], 0.0)
        self.assertAlmostEqual(m["macro_f1"], 1.0 / 3.0)


if __name__ == "__main__":
    unittest.main()
