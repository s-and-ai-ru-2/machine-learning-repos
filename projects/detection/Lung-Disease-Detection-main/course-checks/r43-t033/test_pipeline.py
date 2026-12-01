"""Unit tests for R43-T033 majority-class baseline."""

import json
import unittest
from pathlib import Path

from pipeline import MajorityClassBaseline

FIXTURE_PATH = Path(__file__).parent / "fixture.json"


class TestMajorityClassBaseline(unittest.TestCase):
    def setUp(self) -> None:
        data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        by_id = {r["record_id"]: r for r in data["rows"]}
        self.train = [by_id[i] for i in data["split_design"]["train"]]
        self.test = [by_id[i] for i in data["split_design"]["test"]]

    def test_balanced_train_tie_breaks_to_zero(self) -> None:
        model = MajorityClassBaseline().fit(self.train)
        self.assertEqual(model.majority_label_, 0)
        self.assertEqual(model.predict(self.test), [0, 0])
        self.assertAlmostEqual(model.accuracy(self.test), 0.5)

    def test_imbalanced_train_picks_majority(self) -> None:
        imbalanced = self.train + [dict(self.train[0], record_id="rec-extra", label=1)]
        model = MajorityClassBaseline().fit(imbalanced)
        self.assertEqual(model.majority_label_, 1)


if __name__ == "__main__":
    unittest.main()
