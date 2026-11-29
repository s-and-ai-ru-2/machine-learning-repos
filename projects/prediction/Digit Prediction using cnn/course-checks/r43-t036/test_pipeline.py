import math
import unittest

from pipeline import (
    MAX_EPOCHS,
    MAX_SAMPLES,
    MAX_UPDATE_STEPS,
    SEED,
    load_fixture,
    run_pipeline,
    split_by_group,
    validate_records,
)


class PipelineTests(unittest.TestCase):
    def test_synthetic_fixture_smoke_run(self):
        records = load_fixture()
        splits = split_by_group(records, seed=SEED)
        result = run_pipeline(records, seed=SEED)

        self.assertEqual(len(records), 6)
        self.assertEqual(result.sample_count, 6)
        self.assertEqual(result.split_sizes, {"train": 2, "validation": 2, "test": 2})
        self.assertEqual(result.test_predictions, (1, 0))
        self.assertEqual(result.prediction_shape, (2,))
        self.assertTrue(math.isfinite(result.validation_loss))
        self.assertTrue(math.isfinite(result.test_loss))
        self.assertEqual(result.seed, SEED)
        self.assertEqual(result.update_steps, 0)
        self.assertEqual(result.epochs, 0)
        self.assertLessEqual(result.epochs, MAX_EPOCHS)
        self.assertLessEqual(result.update_steps, MAX_UPDATE_STEPS)
        self.assertLessEqual(result.sample_count, MAX_SAMPLES)
        self.assertEqual(result.device, "cpu")
        self.assertIn("baseline", result.model_name)

        groups = {
            name: {record["group_id"] for record in split_records}
            for name, split_records in splits.items()
        }
        self.assertFalse(groups["train"] & groups["validation"])
        self.assertFalse(groups["train"] & groups["test"])
        self.assertFalse(groups["validation"] & groups["test"])

    def test_fixture_has_exact_pixel_patterns(self):
        records = load_fixture()
        zeros = [record for record in records if record["label"] == 0]
        diagonals = [record for record in records if record["label"] == 1]

        self.assertEqual(len(zeros), 3)
        self.assertEqual(len(diagonals), 3)
        self.assertTrue(
            all(
                pixel == 0
                for record in zeros
                for row in record["pixels"]
                for pixel in row
            )
        )
        self.assertTrue(
            all(
                record["pixels"][row][row] == 255
                and all(
                    pixel == (255 if column == row else 0)
                    for column, pixel in enumerate(record["pixels"][row])
                )
                for record in diagonals
                for row in range(4)
            )
        )

    def test_duplicate_record_ids_fail(self):
        records = load_fixture()
        records[1]["record_id"] = records[0]["record_id"]
        with self.assertRaisesRegex(ValueError, "duplicate record_id"):
            validate_records(records)

    def test_invalid_pixel_shape_fails(self):
        records = load_fixture()
        records[0]["pixels"] = [[0, 0], [0, 0]]
        with self.assertRaisesRegex(ValueError, "shape \\(4, 4\\)"):
            validate_records(records)

    def test_sample_limit_fails(self):
        records = load_fixture() * 6
        with self.assertRaisesRegex(ValueError, "must not exceed 32"):
            validate_records(records)

    def test_insufficient_groups_for_three_way_split_fails(self):
        records = load_fixture()
        records = [record for record in records if record["record_id"] != "zero-003"]
        with self.assertRaisesRegex(ValueError, "at least three distinct groups"):
            split_by_group(records)


if __name__ == "__main__":
    unittest.main()
