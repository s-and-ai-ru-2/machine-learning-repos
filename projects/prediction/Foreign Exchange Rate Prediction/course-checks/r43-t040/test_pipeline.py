import json
import tempfile
import unittest
from pathlib import Path

from pipeline import fit, load_pipeline, predict, save_pipeline


CHECK_DIR = Path(__file__).parent
FIXTURE_PATH = CHECK_DIR / "fixture.json"
PIPELINE_PATH = CHECK_DIR / "pipeline.json"


class SavedPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        cls.rows_by_id = {
            row["record_id"]: row for row in cls.fixture["rows"]
        }
        cls.split = cls.fixture["split"]

    def inference_request(self, row_ids):
        return {
            "schema_version": self.fixture["schema_version"],
            "records": [
                {
                    key: self.rows_by_id[record_id][key]
                    for key in ("record_id", "group_id", "x1", "x2")
                }
                for record_id in row_ids
            ],
        }

    def test_fixture_has_expected_rows_and_disjoint_stratified_split(self):
        rows = self.fixture["rows"]
        self.assertEqual(self.fixture["data_status"], "synthetic_teaching_fixture")
        self.assertEqual(
            self.fixture["schema"],
            ["record_id", "group_id", "x1", "x2", "label"],
        )
        self.assertEqual(len(rows), 8)
        self.assertEqual([row["x1"] for row in rows], list(range(8)))
        self.assertEqual([row["x2"] for row in rows], [1] * 8)
        self.assertEqual([row["label"] for row in rows], [0] * 4 + [1] * 4)
        self.assertEqual(len({row["record_id"] for row in rows}), 8)
        self.assertEqual(len({row["group_id"] for row in rows}), 8)

        partitions = [
            set(self.split[name]) for name in ("train", "validation", "test")
        ]
        self.assertEqual(set.union(*partitions), set(self.rows_by_id))
        self.assertEqual(sum(map(len, partitions)), 8)
        self.assertEqual(set.intersection(*partitions), set())
        for partition in partitions:
            labels = [self.rows_by_id[row_id]["label"] for row_id in partition]
            self.assertEqual(labels.count(0), labels.count(1))

    def test_saved_pipeline_predictions_match_fitted_pipeline(self):
        training_rows = [
            self.rows_by_id[record_id] for record_id in self.split["train"]
        ]
        fitted = fit(training_rows, self.fixture["schema_version"])
        self.assertEqual(fitted, load_pipeline(PIPELINE_PATH))
        with tempfile.TemporaryDirectory() as temp_dir:
            saved_path = Path(temp_dir) / "pipeline.json"
            save_pipeline(fitted, saved_path)
            reloaded = load_pipeline(saved_path)

        request = self.inference_request(self.split["test"])
        self.assertEqual(
            predict(fitted, request),
            [{"record_id": "fx-row-004", "prediction": 0},
             {"record_id": "fx-row-008", "prediction": 1}],
        )
        self.assertEqual(predict(fitted, request), predict(reloaded, request))

    def test_inference_needs_no_labels(self):
        request = self.inference_request(["fx-row-001"])
        self.assertNotIn("label", request["records"][0])
        self.assertEqual(
            predict(load_pipeline(PIPELINE_PATH), request),
            [{"record_id": "fx-row-001", "prediction": 0}],
        )

    def test_inference_rejects_missing_extra_and_invalid_fields(self):
        pipeline = load_pipeline(PIPELINE_PATH)
        request = self.inference_request(["fx-row-001"])

        missing_field = dict(request["records"][0])
        del missing_field["x2"]
        with self.assertRaisesRegex(ValueError, "schema mismatch"):
            predict(pipeline, {"schema_version": 1, "records": [missing_field]})

        extra_field = dict(request["records"][0], label=0)
        with self.assertRaisesRegex(ValueError, "schema mismatch"):
            predict(pipeline, {"schema_version": 1, "records": [extra_field]})

        invalid_number = dict(request["records"][0], x1=float("nan"))
        with self.assertRaisesRegex(ValueError, "must be finite"):
            predict(pipeline, {"schema_version": 1, "records": [invalid_number]})

    def test_schema_and_format_version_mismatches_fail_clearly(self):
        pipeline = load_pipeline(PIPELINE_PATH)
        with self.assertRaisesRegex(ValueError, "input schema version"):
            predict(pipeline, {"schema_version": 2, "records": []})

        changed_schema = dict(pipeline, schema_version=2)
        with self.assertRaisesRegex(ValueError, "pipeline schema version"):
            predict(changed_schema, {"schema_version": 1, "records": []})

        changed_format = dict(pipeline, format_version=2)
        with self.assertRaisesRegex(ValueError, "pipeline format version"):
            predict(changed_format, {"schema_version": 1, "records": []})

    def test_training_rejects_missing_class_and_invalid_schema(self):
        training_rows = [
            self.rows_by_id[record_id] for record_id in self.split["train"]
        ]
        only_one_class = [row for row in training_rows if row["label"] == 0]
        with self.assertRaisesRegex(ValueError, "both labels"):
            fit(only_one_class)
        with self.assertRaisesRegex(ValueError, "input schema version"):
            fit(training_rows, schema_version=2)
        with self.assertRaisesRegex(ValueError, "input schema version"):
            fit(training_rows, schema_version=True)


if __name__ == "__main__":
    unittest.main()
