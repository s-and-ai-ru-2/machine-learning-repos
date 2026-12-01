import json
from pathlib import Path
import unittest

from checks import fit_preprocessor


HERE = Path(__file__).parent


def load_fixture():
    with (HERE / "fixture.json").open(encoding="utf-8") as fixture_file:
        return json.load(fixture_file)


class PreprocessingTests(unittest.TestCase):
    def fit_fixture(self, fixture):
        return fit_preprocessor(fixture["rows"], fixture["split"], fixture["feature_order"])

    def test_literal_fixture_fit_and_output_contract(self):
        fixture = load_fixture()
        rows = fixture["rows"]
        self.assertEqual(len(rows), 8)
        self.assertEqual([row["x1"] for row in rows], list(range(8)))
        self.assertEqual([row["x2"] for row in rows], [1] * 8)
        self.assertEqual([row["label"] for row in rows], [0] * 4 + [1] * 4)

        preprocessor = self.fit_fixture(fixture)
        self.assertEqual(preprocessor.means, (2.5, 1.0))
        output = preprocessor.transform([rows[0], rows[7]], fixture["feature_order"])
        self.assertEqual(output.values, ((-2.5, 0.0), (4.5, 0.0)))
        self.assertEqual(output.shape, (2, 2))
        self.assertEqual(output.dtype, "float64")
        self.assertTrue(all(type(value) is float for row in output.values for value in row))

    def test_transform_cannot_fit_and_held_out_values_do_not_change_means(self):
        fixture = load_fixture()
        preprocessor = self.fit_fixture(fixture)
        self.assertFalse(hasattr(preprocessor, "fit"))
        self.assertFalse(hasattr(preprocessor, "fit_transform"))

        altered_rows = [dict(row) for row in fixture["rows"]]
        for row in altered_rows:
            if row["record_id"] in fixture["split"]["validation"] + fixture["split"]["test"]:
                row["x1"] = 1000
        altered = fit_preprocessor(altered_rows, fixture["split"], fixture["feature_order"])
        self.assertEqual(altered.means, preprocessor.means)

    def test_feature_order_and_missing_values_are_rejected(self):
        fixture = load_fixture()
        preprocessor = self.fit_fixture(fixture)
        with self.assertRaisesRegex(ValueError, "feature order"):
            preprocessor.transform(fixture["rows"], ["x2", "x1"])
        with self.assertRaisesRegex(ValueError, "x1 is missing"):
            preprocessor.transform([{"x1": None, "x2": 1}], fixture["feature_order"])
        with self.assertRaisesRegex(ValueError, "x2 is missing"):
            preprocessor.transform([{"x1": 2}], fixture["feature_order"])

    def test_invalid_labels_and_split_contamination_are_rejected(self):
        fixture = load_fixture()
        invalid_label_rows = [dict(row) for row in fixture["rows"]]
        invalid_label_rows[-1]["label"] = 2
        with self.assertRaisesRegex(ValueError, "label must be integer"):
            fit_preprocessor(invalid_label_rows, fixture["split"], fixture["feature_order"])

        contaminated_rows = [dict(row) for row in fixture["rows"]]
        contaminated_rows[-1]["group_id"] = contaminated_rows[0]["group_id"]
        with self.assertRaisesRegex(ValueError, "group IDs overlap"):
            fit_preprocessor(contaminated_rows, fixture["split"], fixture["feature_order"])

    def test_transform_rejects_non_numeric_and_non_finite_values(self):
        fixture = load_fixture()
        preprocessor = self.fit_fixture(fixture)
        with self.assertRaisesRegex(ValueError, "must be numeric"):
            preprocessor.transform([{"x1": "3", "x2": 1}], fixture["feature_order"])
        with self.assertRaisesRegex(ValueError, "must be finite"):
            preprocessor.transform([{"x1": float("nan"), "x2": 1}], fixture["feature_order"])


if __name__ == "__main__":
    unittest.main()