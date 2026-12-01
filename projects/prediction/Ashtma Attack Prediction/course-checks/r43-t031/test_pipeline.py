"""Unit tests for R43-T031 schema validator."""

import json
import unittest
from pathlib import Path

from pipeline import validate_records

FIXTURE_PATH = Path(__file__).parent / "fixture.json"


class TestSchemaValidator(unittest.TestCase):
    def setUp(self) -> None:
        self.data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        self.rows = self.data["rows"]

    def test_valid_fixture_passes(self) -> None:
        ok, errors = validate_records(self.rows)
        self.assertTrue(ok)
        self.assertEqual(errors, [])
        self.assertEqual(len(self.rows), 8)
        self.assertEqual([r["x1"] for r in self.rows], [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertTrue(all(r["x2"] == 1 for r in self.rows))
        self.assertEqual([r["label"] for r in self.rows], [0, 0, 0, 0, 1, 1, 1, 1])

    def test_missing_id_fails_with_reason(self) -> None:
        bad = [dict(self.rows[0], record_id="")]
        ok, errors = validate_records(bad)
        self.assertFalse(ok)
        self.assertEqual(errors[0]["field"], "record_id")
        self.assertIn("missing", errors[0]["reason"])

    def test_malformed_numeric_and_tensor_fail(self) -> None:
        bad = [
            dict(self.rows[0], x1="not-a-number"),
            dict(self.rows[1], x2=[1, 2]),
            dict(self.rows[2], label=2),
        ]
        ok, errors = validate_records(bad)
        self.assertFalse(ok)
        self.assertEqual({e["field"] for e in errors}, {"x1", "x2", "label"})

    def test_duplicate_record_id_fails(self) -> None:
        bad = [self.rows[0], dict(self.rows[1], record_id=self.rows[0]["record_id"])]
        ok, errors = validate_records(bad)
        self.assertFalse(ok)
        self.assertTrue(any(e["field"] == "record_id" and "duplicate" in e["reason"] for e in errors))


if __name__ == "__main__":
    unittest.main()
