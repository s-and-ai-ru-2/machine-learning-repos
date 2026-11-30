"""Tests for R43-T028. SYNTHETIC DATA - pipeline verification only."""
import contextlib
import io
import unittest

import pipeline

ALL_IDS = ["r01", "r02", "r03", "r04", "r05", "r06", "r07", "r08"]


class TestErrorAnalysis(unittest.TestCase):
    def setUp(self):
        self.rows = pipeline.load_fixture()
        self.preds = pipeline.make_predictions(self.rows)
        self.errors = pipeline.error_rows(self.preds)

    def test_fixture_schema_and_values(self):
        self.assertEqual(len(self.rows), 8)
        self.assertEqual(sorted(self.rows[0].keys()),
                         sorted(["record_id", "group_id", "x1", "x2", "label"]))
        self.assertEqual([r["x1"] for r in self.rows], [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertEqual([r["x2"] for r in self.rows], [1] * 8)
        self.assertEqual([r["label"] for r in self.rows], [0, 0, 0, 0, 1, 1, 1, 1])

    def test_stable_record_and_group_ids(self):
        self.assertEqual([r["record_id"] for r in self.rows], ALL_IDS)
        self.assertEqual([r["group_id"] for r in self.rows],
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
        labels = {r["record_id"]: r["label"] for r in self.rows}
        for name, expected_ones in (("train", 2), ("val", 1), ("test", 1)):
            ids = pipeline.SPLIT[name]
            ones = sum(labels[i] for i in ids)
            self.assertEqual(ones, expected_ones)
            self.assertEqual(len(ids) - ones, expected_ones)

    def test_rule_alone_makes_no_errors(self):
        preds = pipeline.make_predictions(self.rows, injected_id=None)
        self.assertEqual(pipeline.error_rows(preds), [])

    def test_injected_wrong_prediction_is_in_report(self):
        self.assertEqual(len(self.errors), 1)
        self.assertEqual(self.errors[0], {
            "record_id": "r04",
            "split": "test",
            "expected": 0,
            "predicted": 1,
            "reason_category": "injected_fault",
        })

    def test_correct_predictions_are_not_in_report(self):
        reported = [e["record_id"] for e in self.errors]
        for rid in ALL_IDS:
            if rid != "r04":
                self.assertNotIn(rid, reported)
        self.assertEqual(len(self.preds) - len(self.errors), 7)

    def test_aggregate_counts_match_detailed_rows(self):
        counts = pipeline.count_by_reason(self.errors)
        for reason in pipeline.REASONS:
            in_rows = len([e for e in self.errors if e["reason_category"] == reason])
            self.assertEqual(counts[reason], in_rows)
        self.assertEqual(sum(counts.values()), len(self.errors))
        self.assertEqual(counts, {"injected_fault": 1,
                                  "false_positive": 0,
                                  "false_negative": 0})

    def test_report_text(self):
        text = pipeline.format_report(self.preds, self.errors)
        self.assertIn("SYNTHETIC DATA", text)
        self.assertIn("r04,test,0,1,injected_fault", text)
        self.assertIn("total errors: 1", text)
        self.assertIn("injected_fault: 1", text)
        for rid in ALL_IDS:
            if rid != "r04":
                self.assertNotIn(rid + ",", text)

    def test_injection_on_another_record_uses_that_record_id(self):
        preds = pipeline.make_predictions(self.rows, injected_id="r07",
                                          injected_value=0)
        errs = pipeline.error_rows(preds)
        self.assertEqual([e["record_id"] for e in errs], ["r07"])
        self.assertEqual(errs[0]["expected"], 1)
        self.assertEqual(errs[0]["predicted"], 0)
        self.assertEqual(errs[0]["split"], "val")
        self.assertEqual(errs[0]["reason_category"], "injected_fault")

    def test_injection_equal_to_truth_is_not_an_error(self):
        preds = pipeline.make_predictions(self.rows, injected_id="r04",
                                          injected_value=0)
        self.assertEqual(pipeline.error_rows(preds), [])

    def test_unknown_record_id_raises(self):
        with self.assertRaises(ValueError):
            pipeline.split_of("r99")

    def test_main_prints_report_and_returns_zero(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = pipeline.main()
        self.assertEqual(code, 0)
        self.assertIn("total errors: 1", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
