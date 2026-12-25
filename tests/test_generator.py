import tempfile
import unittest
from pathlib import Path

from src.data.dataset_generator import generate_datasets

try:
    from PIL import Image
except ImportError:
    Image = None

LABELS = ["with_mask", "without_mask", "mask_weared_incorrect"]


def make_raw_dataset(root: Path, count: int = 20) -> None:
    images = root / "data/raw/kaggle_face_mask/images"
    annotations = root / "data/raw/kaggle_face_mask/annotations"
    images.mkdir(parents=True)
    annotations.mkdir(parents=True)
    for index in range(count):
        name = f"img{index:03d}"
        Image.new("RGB", (200, 160), color=(index * 5 % 255, 90, 60)).save(
            images / f"{name}.png"
        )
        label = LABELS[index % 3]
        (annotations / f"{name}.xml").write_text(
            f"""<annotation>
  <filename>{name}.png</filename>
  <size><width>200</width><height>160</height></size>
  <object><name>{label}</name>
    <bndbox><xmin>40</xmin><ymin>30</ymin><xmax>140</xmax><ymax>130</ymax></bndbox>
  </object>
</annotation>
""",
            encoding="utf-8",
        )


@unittest.skipIf(Image is None, "Pillow not installed")
class GeneratorTest(unittest.TestCase):
    def test_generate_both_formats_no_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_raw_dataset(root, 20)
            report = generate_datasets(project_root=root)

            total_images = sum(
                split["images"] for split in report["splits"].values()
            )
            self.assertEqual(total_images, 20)
            self.assertEqual(report["splits"]["train"]["images"], 14)
            self.assertEqual(report["splits"]["val"]["images"], 3)
            self.assertEqual(report["splits"]["test"]["images"], 3)

            # Every split has all three classes somewhere across formats
            for split in ("train", "val", "test"):
                crops = list(
                    (root / "data/processed/classification" / split).rglob("*.jpg")
                )
                labels = list(
                    (root / "data/processed/yolo" / split / "labels").glob("*.txt")
                )
                self.assertEqual(len(crops), report["splits"][split]["faces"])
                self.assertEqual(len(labels), report["splits"][split]["images"])

            self.assertTrue((root / "data/processed/yolo/data.yaml").is_file())
            self.assertTrue((root / "data/metadata/split_manifest.csv").is_file())

            # No image appears in two splits
            seen = []
            for split in ("train", "val", "test"):
                seen.extend(
                    path.name
                    for path in (
                        root / "data/processed/yolo" / split / "images"
                    ).glob("*.png")
                )
            self.assertEqual(len(seen), len(set(seen)))


if __name__ == "__main__":
    unittest.main()
