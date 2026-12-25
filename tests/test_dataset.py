import tempfile
import unittest
import zipfile
from pathlib import Path

from src.data.annotation_converter import annotation_to_yolo, parse_voc_xml
from src.data.dataset_loader import arrange_kaggle_zip
from src.data.duplicate_detector import find_duplicates

try:
    from PIL import Image
except ImportError:
    Image = None

VOC_XML = """<annotation>
  <filename>sample.png</filename>
  <size><width>200</width><height>100</height><depth>3</depth></size>
  <object>
    <name>with_mask</name>
    <bndbox><xmin>20</xmin><ymin>10</ymin><xmax>120</xmax><ymax>90</ymax></bndbox>
  </object>
  <object>
    <name>mask_weared_incorrect</name>
    <bndbox><xmin>130</xmin><ymin>20</ymin><xmax>190</xmax><ymax>80</ymax></bndbox>
  </object>
  <object>
    <name>masked_face</name>
    <bndbox><xmin>0</xmin><ymin>0</ymin><xmax>50</xmax><ymax>50</ymax></bndbox>
  </object>
</annotation>
"""


class AnnotationTest(unittest.TestCase):
    def test_parse_and_convert(self):
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = Path(tmp) / "sample.xml"
            xml_path.write_text(VOC_XML, encoding="utf-8")
            annotation = parse_voc_xml(xml_path)

        self.assertEqual(
            [face.label for face in annotation.faces],
            ["with_mask", "incorrect_mask", "with_mask"],
        )
        lines = annotation_to_yolo(annotation)
        self.assertTrue(lines[0].startswith("0 0.350000 0.500000"))
        self.assertTrue(lines[1].startswith("2 "))


@unittest.skipIf(Image is None, "Pillow not installed")
class ArrangeTest(unittest.TestCase):
    def _make_zip(self, folder: Path) -> Path:
        image_path = folder / "sample.png"
        Image.new("RGB", (200, 100), color=(120, 80, 40)).save(image_path)
        xml_path = folder / "sample.xml"
        xml_path.write_text(VOC_XML, encoding="utf-8")
        zip_path = folder / "dataset.zip"
        with zipfile.ZipFile(zip_path, "w") as archive:
            archive.write(image_path, "images/sample.png")
            archive.write(xml_path, "annotations/sample.xml")
            archive.write(image_path, "images/sample_copy.png")
        return zip_path

    def test_arrange_and_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = arrange_kaggle_zip(self._make_zip(root), project_root=root)

            self.assertEqual(summary["images"], 2)
            self.assertEqual(summary["faces"], 3)
            self.assertEqual(summary["class_counts"]["incorrect_mask"], 1)
            self.assertTrue(
                (root / "data/raw/kaggle_face_mask/images/sample.png").is_file()
            )
            self.assertTrue(
                (root / "data/metadata/dataset_metadata.csv").is_file()
            )
            self.assertTrue(
                (root / "data/metadata/class_distribution.csv").is_file()
            )

    def test_exact_duplicate_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "a.png"
            second = root / "b.png"
            Image.new("RGB", (64, 64), color=(10, 20, 30)).save(first)
            second.write_bytes(first.read_bytes())
            rows = find_duplicates([first, second])
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["duplicate_type"], "exact")


if __name__ == "__main__":
    unittest.main()
