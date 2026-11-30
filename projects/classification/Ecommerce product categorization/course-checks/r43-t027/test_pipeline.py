import copy
import csv
import math
import os
import tempfile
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


class TestConfig(unittest.TestCase):
    def setUp(self):
        self.cfg = pipeline.default_config()

    def test_shipped_config_file_is_valid_and_matches_default(self):
        loaded = pipeline.load_config(pipeline.CONFIG_PATH)
        self.assertEqual(loaded, pipeline.DEFAULT_CONFIG)

    def test_expected_test_split_ids(self):
        self.assertEqual(self.cfg["split"]["test"], ["r04", "r08"])

    def test_split_is_stratified_and_separate(self):
        splits = pipeline.split_rows(pipeline.load_fixture(), self.cfg)
        ids = [r["record_id"] for part in splits.values() for r in part]
        self.assertEqual(len(ids), len(set(ids)))
        for name, part in splits.items():
            self.assertEqual({r["label"] for r in part}, {0, 1}, name)

    def test_unknown_top_level_field_rejected(self):
        self.cfg["surprise"] = 1
        with self.assertRaises(pipeline.ConfigError):
            pipeline.validate_config(self.cfg)

    def test_unknown_algorithm_field_rejected(self):
        self.cfg["algorithm"]["momentum"] = 0.9
        with self.assertRaises(pipeline.ConfigError):
            pipeline.validate_config(self.cfg)

    def test_missing_field_rejected(self):
        del self.cfg["seed"]
        with self.assertRaises(pipeline.ConfigError):
            pipeline.validate_config(self.cfg)

    def test_contradictory_split_rejected(self):
        self.cfg["split"]["val"] = ["r01", "r07"]  # r01 is also in train
        with self.assertRaises(pipeline.ConfigError):
            pipeline.validate_config(self.cfg)

    def test_contradictory_feature_order_rejected(self):
        self.cfg["feature_order"] = ["x1", "x1"]
        with self.assertRaises(pipeline.ConfigError):
            pipeline.validate_config(self.cfg)

    def test_too_many_steps_rejected(self):
        self.cfg["algorithm"]["max_steps"] = 21
        with self.assertRaises(pipeline.ConfigError):
            pipeline.validate_config(self.cfg)

    def test_wrong_schema_version_rejected(self):
        self.cfg["schema_version"] = 2
        with self.assertRaises(pipeline.ConfigError):
            pipeline.validate_config(self.cfg)

    def test_unknown_record_id_rejected(self):
        self.cfg["split"]["test"] = ["r04", "r99"]
        with self.assertRaises(pipeline.ConfigError):
            pipeline.run_pipeline(self.cfg)


class TestReproducibility(unittest.TestCase):
    def setUp(self):
        self.cfg = pipeline.default_config()
        self.result = pipeline.run_pipeline(self.cfg)

    def test_reloaded_config_gives_same_split_and_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "saved_config.json")
            pipeline.save_config(self.cfg, path)
            reloaded = pipeline.load_config(path)
        self.assertEqual(reloaded, self.cfg)
        again = pipeline.run_pipeline(reloaded)
        self.assertEqual(again["split_ids"], self.result["split_ids"])
        self.assertEqual(again["test_predictions"], self.result["test_predictions"])
        self.assertEqual(again, self.result)

    def test_different_seed_changes_probabilities(self):
        other = copy.deepcopy(self.cfg)
        other["seed"] = 28
        self.assertNotEqual(
            pipeline.run_pipeline(other)["test_probs"], self.result["test_probs"]
        )

    def test_outputs_are_finite_and_step_count_recorded(self):
        self.assertEqual(self.result["steps"], 20)
        self.assertTrue(math.isfinite(self.result["train_loss"]))
        for p in self.result["val_probs"] + self.result["test_probs"]:
            self.assertTrue(math.isfinite(p))

    def test_prediction_shape(self):
        self.assertEqual(len(self.result["test_predictions"]), 2)


class TestInputShape(unittest.TestCase):
    def setUp(self):
        cfg = pipeline.default_config()
        rows = pipeline.split_rows(pipeline.load_fixture(), cfg)["train"]
        X = pipeline.make_vectors(rows, cfg["feature_order"])
        y = [r["label"] for r in rows]
        self.model = pipeline.train(X, y, cfg)

    def test_too_few_features_rejected(self):
        with self.assertRaises(pipeline.ShapeError):
            pipeline.predict_proba(self.model, [[0.5]])

    def test_too_many_features_rejected(self):
        with self.assertRaises(pipeline.ShapeError):
            pipeline.predict_proba(self.model, [[0.5, 1.0, 2.0]])

    def test_non_list_input_rejected(self):
        with self.assertRaises(pipeline.ShapeError):
            pipeline.predict_proba(self.model, "not a list")

    def test_correct_shape_accepted(self):
        self.assertEqual(len(pipeline.predict_proba(self.model, [[0.5, 1.0]])), 1)


class TestEnvironment(unittest.TestCase):
    def test_environment_versions_recorded(self):
        env = pipeline.environment_versions()
        self.assertTrue(env["python"])
        self.assertTrue(env["implementation"])
        self.assertIn("standard library", env["dependencies"])


if __name__ == "__main__":
    unittest.main()
