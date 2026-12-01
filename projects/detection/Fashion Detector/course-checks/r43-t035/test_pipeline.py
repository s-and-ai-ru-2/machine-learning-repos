"""Unit tests for R43-T035 train-only preprocessing."""

import json
import unittest
from pathlib import Path

from pipeline import TrainOnlyScaler

FIXTURE_PATH = Path(__file__).parent / "fixture.json"


class TestTrainOnlyScaler(unittest.TestCase):
    def setUp(self) -> None:
        data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        by_id = {r["record_id"]: r for r in data["rows"]}
        self.train = [by_id[i] for i in data["split_design"]["train"]]
        self.test = [by_id[i] for i in data["split_design"]["test"]]

    def test_fit_train_only_and_transform_shape_dtype_values(self) -> None:
        scaler = TrainOnlyScaler().fit(self.train)
        means_before, stds_before = scaler.means_, scaler.stds_
        out = scaler.transform(self.test)
        self.assertEqual(len(out), 2)
        self.assertTrue(all(len(row) == 2 and all(isinstance(v, float) for v in row) for row in out))
        self.assertEqual(scaler.means_, means_before)
        self.assertEqual(scaler.stds_, stds_before)

    def test_rejects_missing_value_and_bad_label(self) -> None:
        scaler = TrainOnlyScaler().fit(self.train)
        with self.assertRaises(ValueError):
            scaler.transform([dict(self.test[0], x1=float("nan"))])
        with self.assertRaises(ValueError):
            scaler.transform([dict(self.test[0], label=99)])


if __name__ == "__main__":
    unittest.main()
