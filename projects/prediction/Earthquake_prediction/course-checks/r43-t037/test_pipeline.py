import copy
import json
import sys
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from pipeline import ConfigurationError, reconstruct, run, validate_fixture


class ReproducibleConfigurationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config_path = HERE / "config.json"
        cls.fixture_path = HERE / "fixture.json"

    def test_reloaded_config_reconstructs_split_and_predictions(self):
        first = run(self.config_path, self.fixture_path)
        second = run(self.config_path, self.fixture_path)

        self.assertEqual(first["config"], second["config"])
        self.assertEqual(first["split_predictions"], second["split_predictions"])
        self.assertEqual(
            first["predictions"],
            {
                "row-001": 0,
                "row-002": 0,
                "row-003": 0,
                "row-004": 0,
                "row-005": 1,
                "row-006": 1,
                "row-007": 1,
                "row-008": 1,
            },
        )
        self.assertEqual(
            first["config"]["split_ids"],
            {
                "train": ["row-001", "row-002", "row-005", "row-006"],
                "validation": ["row-003", "row-007"],
                "test": ["row-004", "row-008"],
            },
        )

    def test_unknown_configuration_field_is_rejected(self):
        config, _, _ = reconstruct(self.config_path, self.fixture_path)
        config["unexpected"] = True

        from pipeline import validate_config

        with self.assertRaises(ConfigurationError):
            validate_config(config)

    def test_incompatible_input_shape_is_rejected(self):
        fixture = json.loads(self.fixture_path.read_text(encoding="utf-8"))
        fixture["rows"][0]["x1"] = [0]
        with self.assertRaises(ConfigurationError):
            validate_fixture(fixture)

    def test_contradictory_algorithm_setting_is_rejected(self):
        config, _, _ = reconstruct(self.config_path, self.fixture_path)
        contradictory = copy.deepcopy(config)
        contradictory["algorithm"]["positive_label"] = 0

        from pipeline import validate_config

        with self.assertRaises(ConfigurationError):
            validate_config(contradictory)

    def test_nonzero_result_count_is_concrete(self):
        result = run(self.config_path, self.fixture_path)
        self.assertEqual(len(result["predictions"]), 8)
        self.assertEqual(
            sum(1 for row in result["predictions"].values() if row == 1),
            4,
        )


if __name__ == "__main__":
    unittest.main()
