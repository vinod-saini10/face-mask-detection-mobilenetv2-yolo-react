import unittest

from src.config import EXPECTED_CLASSES, load_class_mapping, load_config


class ConfigTest(unittest.TestCase):
    def test_class_mapping_is_fixed(self):
        self.assertEqual(load_class_mapping(), EXPECTED_CLASSES)

    def test_split_sums_to_one(self):
        split = load_config()["dataset"]["split"]
        self.assertAlmostEqual(sum(split.values()), 1.0)


if __name__ == "__main__":
    unittest.main()
