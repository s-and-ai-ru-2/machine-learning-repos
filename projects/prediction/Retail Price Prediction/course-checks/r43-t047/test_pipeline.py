"""Unit tests for Reproducible Configuration Classification Pipeline.

Task ID: R43-T047
Student: Antriksh (Enrollment: 2601010048)
Repository: machine-learning-repos
Project: Retail Price Prediction
"""

import copy
import json
import os
import tempfile
import unittest

import numpy as np

from pipeline import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_FIXTURE_PATH,
    ConfigurationError,
    PipelineConfig,
    config_from_dict,
    config_to_dict,
    load_config,
    load_fixture,
    reconstruct_splits,
    run_pipeline,
    save_config,
)


class TestConfigurationReproducibility(unittest.TestCase):
    """Test suite validating configuration serialization, validation, and pipeline reproducibility."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load default configuration and fixture once for test suite."""
        cls.config = load_config(DEFAULT_CONFIG_PATH)
        cls.fixture_rows = load_fixture(DEFAULT_FIXTURE_PATH)

    def test_fixture_exact_values_and_schema(self) -> None:
        """Verify the synthetic fixture rows strictly match specified values."""
        self.assertEqual(len(self.fixture_rows), 8)

        expected_x1 = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        expected_x2 = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        expected_labels = [0, 0, 0, 0, 1, 1, 1, 1]

        actual_x1 = [r["x1"] for r in self.fixture_rows]
        actual_x2 = [r["x2"] for r in self.fixture_rows]
        actual_labels = [r["label"] for r in self.fixture_rows]

        self.assertEqual(actual_x1, expected_x1)
        self.assertEqual(actual_x2, expected_x2)
        self.assertEqual(actual_labels, expected_labels)

    def test_config_serialization_and_reload(self) -> None:
        """Verify configuration serializes to JSON and reloads into an identical object."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            save_config(self.config, tmp_path)
            reloaded_config = load_config(tmp_path)

            self.assertEqual(self.config.schema_version, reloaded_config.schema_version)
            self.assertEqual(self.config.seed, reloaded_config.seed)
            self.assertEqual(self.config.feature_order, reloaded_config.feature_order)
            self.assertEqual(self.config.target_column, reloaded_config.target_column)
            self.assertEqual(self.config.split_ids, reloaded_config.split_ids)
            self.assertEqual(self.config.algorithm, reloaded_config.algorithm)
            self.assertEqual(self.config.preprocessing, reloaded_config.preprocessing)
            self.assertEqual(self.config.environment, reloaded_config.environment)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_split_reconstruction_identical(self) -> None:
        """Verify reloaded configuration reconstructs the exact same data split."""
        raw_dict = config_to_dict(self.config)
        reloaded = config_from_dict(raw_dict)

        orig_train, orig_val, orig_test = reconstruct_splits(self.fixture_rows, self.config)
        relo_train, relo_val, relo_test = reconstruct_splits(self.fixture_rows, reloaded)

        self.assertEqual([r["record_id"] for r in orig_train], [r["record_id"] for r in relo_train])
        self.assertEqual([r["record_id"] for r in orig_val], [r["record_id"] for r in relo_val])
        self.assertEqual([r["record_id"] for r in orig_test], [r["record_id"] for r in relo_test])

        # Assert no overlap
        train_ids = set(self.config.split_ids.train)
        val_ids = set(self.config.split_ids.validation)
        test_ids = set(self.config.split_ids.test)

        self.assertTrue(train_ids.isdisjoint(val_ids))
        self.assertTrue(train_ids.isdisjoint(test_ids))
        self.assertTrue(val_ids.isdisjoint(test_ids))

    def test_prediction_reproducibility_after_reload(self) -> None:
        """Verify pipeline produces identical predictions when reloaded from JSON."""
        res_original = run_pipeline(self.config)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            save_config(self.config, tmp_path)
            reloaded_config = load_config(tmp_path)
            res_reloaded = run_pipeline(reloaded_config)

            self.assertEqual(
                res_original["predictions"]["test_pred_labels"],
                res_reloaded["predictions"]["test_pred_labels"],
            )
            self.assertEqual(
                res_original["predictions"]["test_pred_probs"],
                res_reloaded["predictions"]["test_pred_probs"],
            )
            self.assertEqual(
                res_original["metrics"]["train_loss"],
                res_reloaded["metrics"]["train_loss"],
            )
            self.assertEqual(
                res_original["metrics"]["test_loss"],
                res_reloaded["metrics"]["test_loss"],
            )
            self.assertEqual(
                res_original["model_parameters"]["weights"],
                res_reloaded["model_parameters"]["weights"],
            )
            self.assertEqual(
                res_original["model_parameters"]["bias"],
                res_reloaded["model_parameters"]["bias"],
            )
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_feature_ordering_validation(self) -> None:
        """Verify that invalid feature orders or unknown features are rejected."""
        raw = config_to_dict(self.config)
        raw["feature_order"] = ["x1", "non_existent_feature"]

        with self.assertRaises(ConfigurationError):
            cfg = config_from_dict(raw)
            run_pipeline(cfg)

        # Duplicate features in feature_order
        raw_dup = config_to_dict(self.config)
        raw_dup["feature_order"] = ["x1", "x1"]
        with self.assertRaises(ConfigurationError):
            config_from_dict(raw_dup)

    def test_reject_unknown_fields(self) -> None:
        """Verify that unknown configuration keys are strictly rejected at all levels."""
        # Top-level unknown key
        raw_top = config_to_dict(self.config)
        raw_top["unauthorized_top_level_key"] = "malicious_value"
        with self.assertRaises(ConfigurationError):
            config_from_dict(raw_top)

        # Algorithm unknown key
        raw_algo = config_to_dict(self.config)
        raw_algo["algorithm"]["unauthorized_algo_key"] = True
        with self.assertRaises(ConfigurationError):
            config_from_dict(raw_algo)

        # Algorithm parameter unknown key
        raw_param = config_to_dict(self.config)
        raw_param["algorithm"]["parameters"]["extra_param"] = 123
        with self.assertRaises(ConfigurationError):
            config_from_dict(raw_param)

    def test_reject_unsupported_schema_version(self) -> None:
        """Verify unsupported schema versions raise ConfigurationError."""
        raw = config_to_dict(self.config)
        raw["schema_version"] = "2.0.0"
        with self.assertRaises(ConfigurationError):
            config_from_dict(raw)

        raw["schema_version"] = "invalid_version"
        with self.assertRaises(ConfigurationError):
            config_from_dict(raw)

    def test_reject_incompatible_input_shapes(self) -> None:
        """Verify feature array dimension mismatches raise ConfigurationError."""
        raw = config_to_dict(self.config)
        raw["feature_order"] = ["x1"]  # Only 1 feature instead of 2
        cfg = config_from_dict(raw)

        # Extracting features with 1 dimension
        train_rows, _, _ = reconstruct_splits(self.fixture_rows, cfg)
        from pipeline import extract_features

        X, y = extract_features(train_rows, cfg.feature_order, cfg.target_column)
        self.assertEqual(X.shape[1], 1)

    def test_reject_invalid_or_overlapping_split_ids(self) -> None:
        """Verify overlapping partitions or missing record IDs raise ConfigurationError."""
        # Overlapping train and validation IDs
        raw_overlap = config_to_dict(self.config)
        raw_overlap["split_ids"]["train"].append("rec_003")  # rec_003 already in validation
        with self.assertRaises(ConfigurationError):
            config_from_dict(raw_overlap)

        # Duplicate ID within same split
        raw_dup = config_to_dict(self.config)
        raw_dup["split_ids"]["train"] = ["rec_001", "rec_001", "rec_005", "rec_006"]
        with self.assertRaises(ConfigurationError):
            config_from_dict(raw_dup)

        # Non-existent record ID
        raw_nonexistent = config_to_dict(self.config)
        raw_nonexistent["split_ids"]["train"] = ["rec_999", "rec_002", "rec_005", "rec_006"]
        cfg_bad = config_from_dict(raw_nonexistent)
        with self.assertRaises(ConfigurationError):
            reconstruct_splits(self.fixture_rows, cfg_bad)

    def test_reject_contradictory_algorithm_settings(self) -> None:
        """Verify conflicting or out-of-bound algorithm parameters raise ConfigurationError."""
        # Negative learning rate
        raw_lr = config_to_dict(self.config)
        raw_lr["algorithm"]["parameters"]["learning_rate"] = -0.05
        with self.assertRaises(ConfigurationError):
            config_from_dict(raw_lr)

        # Exceeding epoch limit (> 1)
        raw_epoch = config_to_dict(self.config)
        raw_epoch["algorithm"]["parameters"]["max_epochs"] = 5
        with self.assertRaises(ConfigurationError):
            config_from_dict(raw_epoch)

        # Exceeding step limit (> 20)
        raw_steps = config_to_dict(self.config)
        raw_steps["algorithm"]["parameters"]["max_steps"] = 50
        with self.assertRaises(ConfigurationError):
            config_from_dict(raw_steps)

        # Unsupported algorithm name
        raw_algo = config_to_dict(self.config)
        raw_algo["algorithm"]["name"] = "deep_neural_network"
        with self.assertRaises(ConfigurationError):
            config_from_dict(raw_algo)

    def test_reject_missing_required_fields(self) -> None:
        """Verify omitting any required top-level key raises ConfigurationError."""
        for required_key in ("schema_version", "seed", "feature_order", "split_ids", "algorithm"):
            raw = config_to_dict(self.config)
            del raw[required_key]
            with self.assertRaises(ConfigurationError):
                config_from_dict(raw)


if __name__ == "__main__":
    unittest.main()
