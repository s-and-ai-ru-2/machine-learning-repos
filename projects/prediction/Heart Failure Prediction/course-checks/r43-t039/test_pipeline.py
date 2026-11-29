"""Focused tests for the synthetic R43-T039 classification check."""

import unittest

from pipeline import (
    SEED,
    fit_classifier,
    load_fixture,
    predict_by_id,
    stratified_group_split,
)


class SyntheticPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = load_fixture()
        cls.splits = stratified_group_split(cls.records, seed=SEED)
        cls.classifier = fit_classifier(cls.splits["train"])

    def test_fixture_has_the_exact_requested_values(self):
        self.assertEqual([record["x1"] for record in self.records], list(range(8)))
        self.assertEqual([record["x2"] for record in self.records], [1] * 8)
        self.assertEqual([record["label"] for record in self.records], [0] * 4 + [1] * 4)
        self.assertEqual(
            [(record["record_id"], record["group_id"]) for record in self.records],
            [
                ("r00", "g0"),
                ("r01", "g1"),
                ("r02", "g2"),
                ("r03", "g3"),
                ("r04", "g0"),
                ("r05", "g1"),
                ("r06", "g2"),
                ("r07", "g3"),
            ],
        )

    def test_fixed_split_is_stratified_and_group_disjoint(self):
        groups = {
            name: {record["group_id"] for record in rows}
            for name, rows in self.splits.items()
        }
        self.assertEqual(groups, {
            "train": {"g1", "g2"},
            "validation": {"g3"},
            "test": {"g0"},
        })
        self.assertEqual(len(self.splits["train"]), 4)
        for name in ("validation", "test"):
            self.assertEqual(len(self.splits[name]), 2)
        self.assertFalse(groups["train"] & groups["validation"])
        self.assertFalse(groups["train"] & groups["test"])
        self.assertFalse(groups["validation"] & groups["test"])
        for rows in self.splits.values():
            self.assertEqual([record["label"] for record in rows].count(0),
                             [record["label"] for record in rows].count(1))

    def test_train_only_threshold_produces_documented_validation_and_test_results(self):
        self.assertEqual(self.classifier.threshold, 3.5)
        self.assertEqual(
            predict_by_id(self.classifier, self.splits["validation"]),
            {"r03": 0, "r07": 1},
        )
        self.assertEqual(
            predict_by_id(self.classifier, self.splits["test"]),
            {"r00": 0, "r04": 1},
        )

    def test_record_order_perturbation_preserves_predictions_after_id_alignment(self):
        original = predict_by_id(self.classifier, self.splits["test"])
        reordered = predict_by_id(self.classifier, list(reversed(self.splits["test"])))
        self.assertEqual(reordered, original)
        self.assertEqual(reordered, {"r00": 0, "r04": 1})

    def test_missing_field_is_rejected(self):
        unsupported = dict(self.splits["test"][0])
        del unsupported["x2"]
        with self.assertRaisesRegex(ValueError, "missing fields: x2"):
            predict_by_id(self.classifier, [unsupported])


if __name__ == "__main__":
    unittest.main()
