"""Unit tests for Fast Food Nutrition Analysis Saved-Pipeline Interface.

Task ID: R43-T050
Student: Antriksh (Enrollment: 2601010048)
Repository: machine-learning-repos
Project: Fast Food Nutrition Analysis
"""

import math
import os
import tempfile
import unittest
from typing import Any, Dict, List

from pipeline import (
    DEFAULT_MODEL_PATH,
    PipelineValidationError,
    SavedPipeline,
    fit_and_export_pipeline,
    load_fixture,
    load_pipeline,
)


class TestSavedPipelineInterface(unittest.TestCase):
    """Test suite for SavedPipeline serialization, inference, and schema validation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture_rows = load_fixture()
        cls.pipeline = fit_and_export_pipeline()

    def test_fixture_exact_values(self) -> None:
        """Verify fixture contains exactly 8 rows with required values."""
        self.assertEqual(len(self.fixture_rows), 8)
        self.assertEqual([r["x1"] for r in self.fixture_rows], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        self.assertEqual([r["x2"] for r in self.fixture_rows], [1.0] * 8)
        self.assertEqual([r["label"] for r in self.fixture_rows], [0, 0, 0, 0, 1, 1, 1, 1])

    def test_save_and_reload_predictions_equivalence(self) -> None:
        """Verify predictions before saving and after reloading are identical."""
        preds_before = self.pipeline.predict(self.fixture_rows)
        probs_before = self.pipeline.predict_proba(self.fixture_rows)

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            self.pipeline.save(tmp_path)
            reloaded_pipe = load_pipeline(tmp_path)

            preds_after = reloaded_pipe.predict(self.fixture_rows)
            probs_after = reloaded_pipe.predict_proba(self.fixture_rows)

            self.assertEqual(preds_before, preds_after)
            for pb, pa in zip(probs_before, probs_after):
                self.assertAlmostEqual(pb, pa, places=9)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_inference_requires_no_training_data(self) -> None:
        """Verify pipeline can predict on fresh unlabelled records without training data."""
        fresh_records = [
            {"x1": 10.0, "x2": 1.0},
            {"x1": -5.0, "x2": 1.0},
        ]
        preds = self.pipeline.predict(fresh_records)
        self.assertEqual(len(preds), 2)
        self.assertIn(preds[0], (0, 1))
        self.assertIn(preds[1], (0, 1))

    def test_schema_validation_missing_field(self) -> None:
        """Verify records missing required features raise PipelineValidationError."""
        bad_records = [{"x1": 1.0}]  # missing x2
        with self.assertRaises(PipelineValidationError):
            self.pipeline.predict(bad_records)

    def test_schema_validation_invalid_type(self) -> None:
        """Verify non-convertible types raise PipelineValidationError."""
        bad_records = [{"x1": "not_a_number", "x2": 1.0}]
        with self.assertRaises(PipelineValidationError):
            self.pipeline.predict(bad_records)

    def test_schema_validation_non_finite(self) -> None:
        """Verify non-finite float values raise PipelineValidationError."""
        bad_records = [{"x1": float("nan"), "x2": 1.0}]
        with self.assertRaises(PipelineValidationError):
            self.pipeline.predict(bad_records)

    def test_unsupported_schema_version_rejected(self) -> None:
        """Verify unsupported schema versions raise PipelineValidationError upon instantiation."""
        with self.assertRaises(PipelineValidationError):
            SavedPipeline(
                schema_version="9.9.9",
                seed=42,
                feature_order=["x1", "x2"],
                algorithm_name="logistic_regression",
                algorithm_parameters={},
                model_parameters={"weights": [0.1, 0.2], "bias": 0.0},
                preprocessing_settings={},
            )

    def test_mismatched_model_weights_rejected(self) -> None:
        """Verify weight dimension mismatch against feature_order raises PipelineValidationError."""
        with self.assertRaises(PipelineValidationError):
            SavedPipeline(
                schema_version="1.0.0",
                seed=42,
                feature_order=["x1", "x2"],
                algorithm_name="logistic_regression",
                algorithm_parameters={},
                model_parameters={"weights": [0.1], "bias": 0.0},  # only 1 weight for 2 features
                preprocessing_settings={},
            )


if __name__ == "__main__":
    unittest.main()
