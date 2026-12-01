"""Unit tests for R43-T032 deterministic split manifest."""

import json
import unittest
from pathlib import Path

from pipeline import assert_no_group_leakage, build_split_manifest

FIXTURE_PATH = Path(__file__).parent / "fixture.json"


class TestSplitManifest(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))["rows"]

    def test_deterministic_and_stratified(self) -> None:
        m1 = build_split_manifest(self.rows, seed=43)
        m2 = build_split_manifest(self.rows, seed=43)
        self.assertEqual(m1, m2)
        self.assertEqual(len(m1["train"]), 4)
        self.assertEqual(len(m1["val"]), 2)
        self.assertEqual(len(m1["test"]), 2)
        assert_no_group_leakage(self.rows, m1)

    def test_rejects_group_leakage(self) -> None:
        leaky = {"train": ["rec-01"], "val": ["rec-01"], "test": []}
        with self.assertRaises(ValueError):
            assert_no_group_leakage(self.rows, leaky)


if __name__ == "__main__":
    unittest.main()
