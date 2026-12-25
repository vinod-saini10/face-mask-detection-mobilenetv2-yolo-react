"""Pascal VOC XML parsing and YOLO annotation conversion.

Both starter sources (Kaggle Face Mask Detection and FMLD) annotate faces
in Pascal VOC XML, but with different label names. This module maps every
known alias into the project's fixed three classes.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

LABEL_ALIASES = {
    # Kaggle / Make ML names
    "with_mask": "with_mask",
    "without_mask": "without_mask",
    "mask_weared_incorrect": "incorrect_mask",
    "mask_worn_incorrectly": "incorrect_mask",
    # FMLD names
    "masked_face": "with_mask",
    "unmasked_face": "without_mask",
    "incorrectly_masked_face": "incorrect_mask",
    # Roboflow variants
    "mask_weared_incorrectly": "incorrect_mask",
    "incorrectly_worn_mask": "incorrect_mask",
}

CLASS_TO_ID = {"with_mask": 0, "without_mask": 1, "incorrect_mask": 2}


@dataclass
class FaceAnnotation:
    label: str          # standardized label
    original_label: str
    x_min: float
    y_min: float
    x_max: float
    y_max: float


@dataclass
class ImageAnnotation:
    filename: str
    width: int
    height: int
    faces: list[FaceAnnotation]
    skipped_labels: list[str]


def standardize_label(label: str) -> str | None:
    return LABEL_ALIASES.get(label.strip().lower())


def parse_voc_xml(path: Path) -> ImageAnnotation:
    """Parse one Pascal VOC XML file. Unknown labels are reported, not hidden."""
    root = ET.parse(path).getroot()
    filename = root.findtext("filename", default=path.stem)
    size = root.find("size")
    width = int(float(size.findtext("width", "0"))) if size is not None else 0
    height = int(float(size.findtext("height", "0"))) if size is not None else 0

    faces: list[FaceAnnotation] = []
    skipped: list[str] = []
    for obj in root.findall("object"):
        original = (obj.findtext("name") or "").strip()
        label = standardize_label(original)
        if label is None:
            skipped.append(original)
            continue
        box = obj.find("bndbox")
        if box is None:
            skipped.append(f"{original}:missing_bndbox")
            continue
        faces.append(
            FaceAnnotation(
                label=label,
                original_label=original,
                x_min=float(box.findtext("xmin", "0")),
                y_min=float(box.findtext("ymin", "0")),
                x_max=float(box.findtext("xmax", "0")),
                y_max=float(box.findtext("ymax", "0")),
            )
        )
    return ImageAnnotation(filename, width, height, faces, skipped)


def face_to_yolo(face: FaceAnnotation, width: int, height: int) -> str:
    """Convert one face box to a YOLO line: class x_center y_center w h."""
    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive")
    x_min = min(max(face.x_min, 0.0), float(width))
    x_max = min(max(face.x_max, 0.0), float(width))
    y_min = min(max(face.y_min, 0.0), float(height))
    y_max = min(max(face.y_max, 0.0), float(height))
    if x_max <= x_min or y_max <= y_min:
        raise ValueError(f"Invalid bounding box: {face}")
    x_center = ((x_min + x_max) / 2) / width
    y_center = ((y_min + y_max) / 2) / height
    box_w = (x_max - x_min) / width
    box_h = (y_max - y_min) / height
    return (
        f"{CLASS_TO_ID[face.label]} {x_center:.6f} {y_center:.6f} "
        f"{box_w:.6f} {box_h:.6f}"
    )


def annotation_to_yolo(annotation: ImageAnnotation) -> list[str]:
    return [
        face_to_yolo(face, annotation.width, annotation.height)
        for face in annotation.faces
    ]
