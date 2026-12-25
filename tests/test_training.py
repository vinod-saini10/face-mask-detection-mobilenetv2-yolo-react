import tempfile
import unittest
from pathlib import Path

from src.data.classification_dataset import class_weights, list_crop_samples
from src.evaluation.classification_metrics import classification_metrics

try:
    from PIL import Image
except ImportError:
    Image = None


class MetricsTest(unittest.TestCase):
    def test_metrics(self):
        metrics = classification_metrics([0, 0, 1, 2], [0, 1, 1, 2])
        self.assertEqual(metrics["accuracy"], 0.75)
        self.assertEqual(metrics["per_class"]["incorrect_mask"]["recall"], 1.0)
        self.assertEqual(metrics["confusion_matrix"][0], [1, 1, 0])


@unittest.skipIf(Image is None, "Pillow not installed")
class DatasetMappingTest(unittest.TestCase):
    def test_fixed_mapping_and_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for class_name, count in (
                ("with_mask", 6), ("without_mask", 3), ("incorrect_mask", 1)
            ):
                folder = root / class_name
                folder.mkdir()
                for index in range(count):
                    Image.new("RGB", (40, 40)).save(folder / f"{index}.jpg")
            samples = list_crop_samples(root)
            labels = {label for _, label in samples}
            self.assertEqual(labels, {0, 1, 2})
            weights = class_weights(samples)
            # Rare incorrect_mask must get the largest weight
            self.assertEqual(max(range(3), key=lambda i: weights[i]), 2)


if __name__ == "__main__":
    unittest.main()
