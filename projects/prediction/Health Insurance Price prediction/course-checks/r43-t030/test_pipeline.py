"""SYNTHETIC DATA - pipeline verification only."""

import unittest
import tempfile
from pathlib import Path

import pipeline as p


class TestPipeline(unittest.TestCase):

    def setUp(self):
        self.rows = p.load_fixture()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        path = Path(self.temp.name) / "config.json"
        self.model, self.loaded, self.before, self.after = (
            p.run_round_trip(self.rows, path)
        )

    def test_fixture_count(self):
        self.assertEqual(len(self.rows), 8)

    def test_split_sizes(self):
        self.assertEqual(len(p.SPLIT["train"]), 4)
        self.assertEqual(len(p.SPLIT["val"]), 2)
        self.assertEqual(len(p.SPLIT["test"]), 2)

    def test_record_ids(self):
        self.assertEqual(
            [r["record_id"] for r in self.rows],
            ["r01", "r02", "r03", "r04",
             "r05", "r06", "r07", "r08"]
        )

    def test_schema_version(self):
        self.assertEqual(self.model["schema_version"], 1)

    def test_weights(self):
        self.assertEqual(self.model["weights"], [4.0, 0.0])

    def test_bias(self):
        self.assertEqual(self.model["bias"], -10.0)

    def test_training_steps(self):
        self.assertEqual(self.model["fit"]["training_steps"], 0)

    def test_seed(self):
        self.assertEqual(p.SEED, 42)

    def test_prediction_count(self):
        self.assertEqual(len(self.before), 8)
        self.assertEqual(len(self.after), 8)

    def test_score_difference(self):
        self.assertEqual(
            p.max_abs_diff(self.before, self.after), 0.0
        )

    def test_labels_identical(self):
        self.assertEqual(
            [r["label"] for r in self.before],
            [r["label"] for r in self.after]
        )

    def test_expected_scores(self):
        self.assertEqual(
            [r["score"] for r in self.after],
            [-10.0, -6.0, -2.0, 2.0,
             6.0, 10.0, 14.0, 18.0]
        )

    def test_invalid_saved_models(self):
        for name, text in p.load_cases(self.model):
            with self.subTest(case=name):
                with self.assertRaises(p.PipelineError):
                    p.parse_pipeline_text(text)

    def test_invalid_prediction_inputs(self):
        for name, rows in p.predict_cases():
            with self.subTest(case=name):
                with self.assertRaises(p.PipelineError):
                    p.predict(self.loaded, rows)


if __name__ == "__main__":
    unittest.main()
