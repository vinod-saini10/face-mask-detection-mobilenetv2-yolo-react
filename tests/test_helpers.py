import unittest

from src.utils.helpers import validate_detection


class DetectionTest(unittest.TestCase):
    def test_valid_detection(self):
        result = validate_detection(
            {"x1": 10, "y1": 20, "x2": 110, "y2": 140,
             "class": "with_mask", "confidence": 0.98}
        )
        self.assertEqual(result["class"], "with_mask")

    def test_unknown_class_rejected(self):
        with self.assertRaises(ValueError):
            validate_detection(
                {"x1": 0, "y1": 0, "x2": 10, "y2": 10,
                 "class": "unknown", "confidence": 0.5}
            )

    def test_bad_box_rejected(self):
        with self.assertRaises(ValueError):
            validate_detection(
                {"x1": 10, "y1": 10, "x2": 10, "y2": 20,
                 "class": "without_mask", "confidence": 0.5}
            )


if __name__ == "__main__":
    unittest.main()
