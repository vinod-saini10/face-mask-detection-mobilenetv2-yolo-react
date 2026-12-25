"""Image and annotation validation for arranged datasets."""

from __future__ import annotations

from pathlib import Path

from src.data.annotation_converter import parse_voc_xml

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_IMAGE_SIZE = 32


def validate_image(path: Path) -> dict:
    """Check one image file; returns a report row, never raises."""
    row = {"image_path": str(path), "valid": False, "width": 0,
           "height": 0, "mode": "", "problem": ""}
    try:
        from PIL import Image

        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            row["width"], row["height"] = image.size
            row["mode"] = image.mode
    except Exception as exc:  # corrupted or unsupported file
        row["problem"] = f"unreadable: {exc}"
        return row
    if row["width"] < MIN_IMAGE_SIZE or row["height"] < MIN_IMAGE_SIZE:
        row["problem"] = "image_too_small"
        return row
    row["valid"] = True
    return row


def validate_pair(image_path: Path, annotation_path: Path | None) -> dict:
    """Validate an image plus its VOC annotation and bounding boxes."""
    row = validate_image(image_path)
    row.update({"annotation_path": str(annotation_path or ""),
                "faces": 0, "problems": []})
    if row["problem"]:
        row["problems"].append(row["problem"])
    if annotation_path is None or not annotation_path.is_file():
        row["problems"].append("missing_annotation")
        row["valid"] = False
        return row
    try:
        annotation = parse_voc_xml(annotation_path)
    except Exception as exc:
        row["problems"].append(f"bad_xml: {exc}")
        row["valid"] = False
        return row

    row["faces"] = len(annotation.faces)
    row["annotation"] = annotation
    if annotation.skipped_labels:
        row["problems"].append(f"skipped_labels:{','.join(annotation.skipped_labels)}")
    if not annotation.faces:
        row["problems"].append("no_valid_faces")
    for face in annotation.faces:
        if face.x_max <= face.x_min or face.y_max <= face.y_min:
            row["problems"].append("invalid_box_size")
        if (face.x_min < 0 or face.y_min < 0
                or face.x_max > annotation.width
                or face.y_max > annotation.height):
            row["problems"].append("box_outside_image")
    row["valid"] = row["valid"] and not any(
        problem in row["problems"]
        for problem in ("no_valid_faces", "invalid_box_size")
    )
    return row
