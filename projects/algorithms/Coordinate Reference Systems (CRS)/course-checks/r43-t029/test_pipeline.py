"""Tests for R43-T029. SYNTHETIC DATA - pipeline verification only."""
import contextlib
import copy
import io
import unittest

import pipeline
from pipeline import InvalidInputError

ALL_IDS = ["r01", "r02", "r03", "r04", "r05", "r06", "r07", "r08"]
EXPECTED = {
    "r01": 0, "r02": 0, "r03": 0, "r04": 0,
    "r05": 1, "r06": 1, "r07": 1, "r08": 1,
}


class TestRobustness(unittest.TestCase):
    def setUp(self):
        self.records = pipeline.load_fixture()

    def reject(self, batch):
        with self.assertRaises(InvalidInputError) as ctx:
            pipeline.predict_all(batch)
        return str(ctx.exception)

    def test_fixture_schema_and_values(self):
        self.assertEqual(len(self.records), 8)
        self.assertEqual(sorted(self.records[0].keys()),
                         ["features", "group_id", "label", "record_id"])
        self.assertEqual([r["features"][0] for r in self.records], [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertEqual([r["features"][1] for r in self.records], [1] * 8)
        self.assertEqual([r["label"] for r in self.records], [0, 0, 0, 0, 1, 1, 1, 1])

    def test_stable_record_and_group_ids(self):
        self.assertEqual([r["record_id"] for r in self.records], ALL_IDS)
        self.assertEqual([r["group_id"] for r in self.records],
                         ["g0" + str(i) for i in range(1, 9)])

    def test_split_is_fixed_and_disjoint(self):
        self.assertEqual(pipeline.SPLIT, {
            "train": ["r01", "r02", "r05", "r06"],
            "val": ["r03", "r07"],
            "test": ["r04", "r08"],
        })
        every_id = (pipeline.SPLIT["train"] + pipeline.SPLIT["val"]
                    + pipeline.SPLIT["test"])
        self.assertEqual(sorted(every_id), ALL_IDS)

    def test_split_is_stratified(self):
        labels = {r["record_id"]: r["label"] for r in self.records}
        for name, expected_ones in (("train", 2), ("val", 1), ("test", 1)):
            ids = pipeline.SPLIT[name]
            ones = sum(labels[i] for i in ids)
            self.assertEqual(ones, expected_ones)
            self.assertEqual(len(ids) - ones, expected_ones)

    def test_documented_predictions(self):
        self.assertEqual(pipeline.predict_all(self.records), {
            "r01": 0, "r02": 0, "r03": 0, "r04": 0,
            "r05": 1, "r06": 1, "r07": 1, "r08": 1,
        })

    def test_reordered_rows_have_new_order_and_same_ids(self):
        reordered = pipeline.reorder_records(self.records)
        ids = [r["record_id"] for r in reordered]
        self.assertEqual(ids, pipeline.REORDER)
        self.assertNotEqual(ids, ALL_IDS)
        self.assertEqual(sorted(ids), ALL_IDS)

    def test_reordered_predictions_match_after_id_alignment(self):
        reordered = pipeline.reorder_records(self.records)
        self.assertEqual(pipeline.align(pipeline.predict_all(reordered)),
                         pipeline.align(pipeline.predict_all(self.records)))
        self.assertTrue(pipeline.is_order_invariant(self.records))

    def test_reversed_order_matches_after_id_alignment(self):
        reversed_records = list(reversed(self.records))
        self.assertEqual(pipeline.align(pipeline.predict_all(reversed_records)),
                         pipeline.align(pipeline.predict_all(self.records)))

    def test_alignment_is_needed(self):
        reordered = pipeline.reorder_records(self.records)
        original_list = [pipeline.predict_one(r["features"]) for r in self.records]
        reordered_list = [pipeline.predict_one(r["features"]) for r in reordered]
        self.assertNotEqual(original_list, reordered_list)

    def test_predict_does_not_change_input(self):
        before = copy.deepcopy(self.records)
        pipeline.predict_all(self.records)
        pipeline.reorder_records(self.records)
        self.assertEqual(self.records, before)

    def test_missing_field_is_rejected(self):
        self.assertEqual(self.reject([{"record_id": "r01"}]),
                         "missing field: features")
        self.assertEqual(self.reject([{"features": [0, 1]}]),
                         "missing field: record_id")

    def test_missing_value_is_rejected(self):
        self.assertEqual(self.reject([{"record_id": "r01", "features": [None, 1]}]),
                         "missing value in features")
        self.assertEqual(self.reject([{"record_id": "r01", "features": [0, None]}]),
                         "missing value in features")

    def test_shape_mismatch_is_rejected(self):
        self.assertEqual(self.reject([{"record_id": "r01", "features": [0]}]),
                         "shape mismatch: expected 2 features, got 1")
        self.assertEqual(self.reject([{"record_id": "r01", "features": [0, 1, 1]}]),
                         "shape mismatch: expected 2 features, got 3")
        self.assertEqual(self.reject([{"record_id": "r01", "features": 5}]),
                         "features must be a list")

    def test_unseen_token_is_rejected(self):
        self.assertEqual(self.reject([{"record_id": "r01", "features": ["abc", 1]}]),
                         "non-numeric value in features")
        self.assertEqual(self.reject([{"record_id": "r01", "features": [True, 1]}]),
                         "non-numeric value in features")

    def test_duplicate_id_is_rejected(self):
        batch = [{"record_id": "r01", "features": [0, 1]},
                 {"record_id": "r01", "features": [1, 1]}]
        self.assertEqual(self.reject(batch), "duplicate record_id: r01")

    def test_one_bad_record_rejects_whole_batch(self):
        batch = self.records + [{"record_id": "r09", "features": [0]}]
        self.assertEqual(self.reject(batch),
                         "shape mismatch: expected 2 features, got 1")

    def test_reorder_with_wrong_ids_is_rejected(self):
        with self.assertRaises(InvalidInputError):
            pipeline.reorder_records(self.records, order=["r01"])

    def test_report_text(self):
        text = pipeline.format_report(self.records)
        self.assertIn("SYNTHETIC DATA", text)
        self.assertIn("reordered order: r08 r03 r06 r01 r07 r02 r05 r04", text)
        self.assertIn("same after ID alignment: yes", text)
        self.assertIn("duplicate_id: rejected: duplicate record_id: r01", text)

    def test_main_prints_report_and_returns_zero(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = pipeline.main()
        self.assertEqual(code, 0)
        self.assertIn("same after ID alignment: yes", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
