import csv
import math
import unittest

import pipeline


class TestFixture(unittest.TestCase):
    def test_fixture_matches_spec(self):
        with open(pipeline.FIXTURE_PATH, newline="") as f:
            reader = csv.DictReader(f)
            self.assertEqual(
                reader.fieldnames, ["record_id", "group_id", "x1", "x2", "label"]
            )
            rows = list(reader)
        self.assertEqual(len(rows), 8)
        self.assertEqual([int(r["x1"]) for r in rows], [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertEqual([int(r["x2"]) for r in rows], [1] * 8)
        self.assertEqual([int(r["label"]) for r in rows], [0, 0, 0, 0, 1, 1, 1, 1])

    def test_ids_are_unique(self):
        rows = pipeline.load_fixture()
        self.assertEqual(len({r["record_id"] for r in rows}), 8)


class TestSplit(unittest.TestCase):
    def setUp(self):
        self.splits = pipeline.split_rows(pipeline.load_fixture())

    def test_split_has_no_overlap_and_covers_all_rows(self):
        ids = [r["record_id"] for part in self.splits.values() for r in part]
        self.assertEqual(len(ids), 8)
        self.assertEqual(len(set(ids)), 8)

    def test_split_is_stratified(self):
        for name, part in self.splits.items():
            labels = {r["label"] for r in part}
            self.assertEqual(labels, {0, 1}, name + " must contain both labels")

    def test_expected_test_labels(self):
        self.assertEqual([r["label"] for r in self.splits["test"]], [0, 1])

    def test_missing_record_fails(self):
        bad_split = {"train": ["r01", "r99"], "val": [], "test": []}
        with self.assertRaises(KeyError):
            pipeline.split_rows(pipeline.load_fixture(), bad_split)


class TestTraining(unittest.TestCase):
    def setUp(self):
        self.result = pipeline.run_pipeline()

    def test_step_count_recorded_and_bounded(self):
        self.assertEqual(self.result["steps"], 20)
        self.assertEqual(len(self.result["train_losses"]), 20)

    def test_losses_are_finite(self):
        for loss in self.result["train_losses"] + [self.result["val_loss"]]:
            self.assertTrue(math.isfinite(loss))

    def test_training_loss_goes_down(self):
        losses = self.result["train_losses"]
        self.assertLess(losses[-1], losses[0])

    def test_prediction_shape(self):
        self.assertEqual(len(self.result["test_predictions"]), 2)
        self.assertEqual(len(self.result["test_probs"]), 2)
        for p in self.result["test_predictions"]:
            self.assertIn(p, (0, 1))

    def test_same_seed_same_result(self):
        self.assertEqual(pipeline.run_pipeline(), self.result)

    def test_too_many_steps_rejected(self):
        rows = pipeline.split_rows(pipeline.load_fixture())["train"]
        with self.assertRaises(ValueError):
            pipeline.train(rows, max_steps=21)


if __name__ == "__main__":
    unittest.main()
