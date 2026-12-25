import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.evaluation.yolo_metrics import extract_yolo_metrics
from src.training.train_yolo import count_split, validate_dataset


def make_split(root: Path, split: str, labels: list[str]) -> None:
    (root / split / "images").mkdir(parents=True)
    (root / split / "labels").mkdir(parents=True)
    for index, content in enumerate(labels):
        (root / split / "images" / f"{index}.jpg").write_bytes(b"x")
        (root / split / "labels" / f"{index}.txt").write_text(
            content, encoding="utf-8"
        )


class YoloDatasetTest(unittest.TestCase):
    def test_counts_faces_per_class(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_split(root, "train", [
                "0 0.5 0.5 0.2 0.2\n2 0.3 0.3 0.1 0.1\n",
                "1 0.5 0.5 0.3 0.3\n",
            ])
            info = count_split(root, "train")
            self.assertEqual(info["images"], 2)
            self.assertEqual(info["faces"], {
                "with_mask": 1, "without_mask": 1, "incorrect_mask": 1,
            })

    def test_bad_label_fails_loudly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_split(root, "train", ["7 0.5 0.5 0.2 0.2\n"])
            with self.assertRaises(ValueError):
                count_split(root, "train")

    def test_validate_dataset_needs_data_yaml(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                validate_dataset(Path(tmp))


class YoloMetricsTest(unittest.TestCase):
    def test_extracts_overall_and_per_class(self):
        fake = SimpleNamespace(box=SimpleNamespace(
            mp=0.81, mr=0.77, map50=0.85, map=0.55,
            ap_class_index=[0, 1, 2],
            ap50=[0.95, 0.88, 0.42],
            ap=[0.70, 0.60, 0.25],
        ))
        metrics = extract_yolo_metrics(fake)
        self.assertEqual(metrics["map50"], 0.85)
        self.assertEqual(
            metrics["per_class"]["incorrect_mask"]["ap50"], 0.42)

    def test_missing_class_is_none_not_zero(self):
        fake = SimpleNamespace(box=SimpleNamespace(
            mp=0.9, mr=0.9, map50=0.9, map=0.6,
            ap_class_index=[0], ap50=[0.9], ap=[0.6],
        ))
        metrics = extract_yolo_metrics(fake)
        self.assertIsNone(metrics["per_class"]["incorrect_mask"]["ap50"])


if __name__ == "__main__":
    unittest.main()
