import json
from pathlib import Path
import unittest

from checks import build_split_manifest, validate_manifest


HERE = Path(__file__).parent


def load_fixture():
    with (HERE / "fixture.json").open(encoding="utf-8") as fixture_file:
        return json.load(fixture_file)


class SplitManifestTests(unittest.TestCase):
    def test_literal_fixture_and_manifest_are_repeatable(self):
        fixture = load_fixture()
        rows = fixture["rows"]
        self.assertEqual([row["record_id"] for row in rows], [f"t{i}" for i in range(1, 7)])
        self.assertEqual([row["text"] for row in rows],
                         ["red apple", "green apple", "blue sky", "dark sky", "red fruit", "blue cloud"])
        self.assertEqual([row["label"] for row in rows], [1, 1, 0, 0, 1, 0])
        expected = fixture["split"]
        self.assertEqual(build_split_manifest(rows), expected)
        self.assertEqual(build_split_manifest(rows), expected)

    def test_overlapping_ids_and_groups_are_rejected(self):
        fixture = load_fixture()
        rows = fixture["rows"]
        overlapping = {"train": ["t1", "t2", "t3", "t4"], "validation": ["t4"], "test": ["t6", "t5"]}
        with self.assertRaisesRegex(ValueError, "record IDs overlap"):
            validate_manifest(rows, overlapping)

        grouped_rows = [dict(row) for row in rows]
        grouped_rows[0]["group_id"] = "same-group"
        grouped_rows[4]["group_id"] = "same-group"
        with self.assertRaisesRegex(ValueError, "group_id values overlap"):
            validate_manifest(grouped_rows, fixture["split"])

    def test_time_series_splits_must_be_chronological(self):
        rows = [
            {"record_id": "a", "timestamp": "2026-01-03T00:00:00"},
            {"record_id": "b", "timestamp": "2026-01-02T00:00:00"},
            {"record_id": "c", "timestamp": "2026-01-01T00:00:00"},
        ]
        manifest = {"train": ["a"], "validation": ["b"], "test": ["c"]}
        with self.assertRaisesRegex(ValueError, "chronological"):
            validate_manifest(rows, manifest)

    def test_duplicate_or_unassigned_record_ids_are_rejected(self):
        fixture = load_fixture()
        duplicate_rows = fixture["rows"] + [dict(fixture["rows"][0])]
        with self.assertRaisesRegex(ValueError, "record IDs must be unique"):
            build_split_manifest(duplicate_rows)

        incomplete = dict(fixture["split"], test=[])
        with self.assertRaisesRegex(ValueError, "assigned exactly once"):
            validate_manifest(fixture["rows"], incomplete)


if __name__ == "__main__":
    unittest.main()