"""Arrange a downloaded dataset zip into the project layout and audit it.

Input: the Kaggle Face Mask Detection zip (images/ + annotations/).
Output layout:

    data/raw/kaggle_face_mask/images/*.png
    data/raw/kaggle_face_mask/annotations/*.xml
    data/metadata/dataset_metadata.csv
    data/metadata/class_distribution.csv
    data/metadata/duplicate_report.csv
    data/metadata/invalid_images.csv

Original files are copied, never modified. Nothing here deletes data.
"""

from __future__ import annotations

import csv
import shutil
import zipfile
from collections import Counter
from pathlib import Path

from src.config import PROJECT_ROOT
from src.data.data_validator import IMAGE_SUFFIXES, validate_pair
from src.data.duplicate_detector import find_duplicates

FMLD_ANNOTATIONS_URL = (
    "https://raw.githubusercontent.com/borutb-fri/FMLD/"
    "5810cfd72fc03110d34d284b22422623b023ba36/FMLD_annotations.zip"
)


def safe_extract(zip_path: Path, destination: Path) -> None:
    """Extract a zip, refusing entries that escape the destination."""
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            target = (root / member.filename).resolve()
            if root not in target.parents and target != root:
                raise ValueError(f"Unsafe zip entry: {member.filename}")
        archive.extractall(root)


def _find_files(folder: Path, suffixes: set[str]) -> list[Path]:
    return sorted(
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in suffixes
    )


def arrange_kaggle_zip(zip_path: Path, project_root: Path = PROJECT_ROOT) -> dict:
    """Extract, arrange, validate, and report on the Kaggle starter dataset."""
    if not zip_path.is_file():
        raise FileNotFoundError(f"Dataset zip not found: {zip_path}")

    interim = project_root / "data" / "interim" / "kaggle_extract"
    if interim.exists():
        shutil.rmtree(interim)
    safe_extract(zip_path, interim)

    images = _find_files(interim, IMAGE_SUFFIXES)
    annotations = {path.stem: path for path in _find_files(interim, {".xml"})}
    if not images:
        raise ValueError("No images found inside the zip")

    raw_images = project_root / "data" / "raw" / "kaggle_face_mask" / "images"
    raw_annotations = (
        project_root / "data" / "raw" / "kaggle_face_mask" / "annotations"
    )
    raw_images.mkdir(parents=True, exist_ok=True)
    raw_annotations.mkdir(parents=True, exist_ok=True)

    metadata_rows: list[dict] = []
    invalid_rows: list[dict] = []
    class_counts: Counter[str] = Counter()
    arranged_images: list[Path] = []

    for image in images:
        target_image = raw_images / image.name
        shutil.copy2(image, target_image)
        arranged_images.append(target_image)

        annotation = annotations.get(image.stem)
        target_annotation = None
        if annotation is not None:
            target_annotation = raw_annotations / annotation.name
            shutil.copy2(annotation, target_annotation)

        result = validate_pair(target_image, target_annotation)
        faces = []
        if "annotation" in result:
            faces = result["annotation"].faces
        for face in faces:
            class_counts[face.label] += 1
            metadata_rows.append(
                {
                    "image_path": str(target_image.relative_to(project_root)),
                    "source_dataset": "kaggle_face_mask",
                    "original_label": face.original_label,
                    "standardized_label": face.label,
                    "bounding_box": (
                        f"{face.x_min:.0f},{face.y_min:.0f},"
                        f"{face.x_max:.0f},{face.y_max:.0f}"
                    ),
                    "image_width": result["width"],
                    "image_height": result["height"],
                    "annotation_status": "ok",
                    "duplicate_status": "unknown",
                }
            )
        if not result["valid"] or result["problems"]:
            invalid_rows.append(
                {
                    "image_path": str(target_image.relative_to(project_root)),
                    "valid": result["valid"],
                    "faces": result["faces"],
                    "problems": ";".join(result["problems"]),
                }
            )

    duplicate_rows = find_duplicates(arranged_images)
    duplicate_paths = {
        str(Path(row["image_path"]).relative_to(project_root))
        for row in duplicate_rows
    }
    for row in metadata_rows:
        row["duplicate_status"] = (
            "duplicate" if row["image_path"] in duplicate_paths else "unique"
        )

    metadata_dir = project_root / "data" / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(metadata_dir / "dataset_metadata.csv", metadata_rows)
    _write_csv(
        metadata_dir / "class_distribution.csv",
        [{"class": label, "faces": class_counts.get(label, 0)}
         for label in ("with_mask", "without_mask", "incorrect_mask")],
    )
    _write_csv(
        metadata_dir / "duplicate_report.csv",
        [
            {**row,
             "image_path": str(Path(row["image_path"]).relative_to(project_root))}
            for row in duplicate_rows
        ],
        fieldnames=["image_path", "duplicate_type", "group_key", "group_size"],
    )
    _write_csv(
        metadata_dir / "invalid_images.csv", invalid_rows,
        fieldnames=["image_path", "valid", "faces", "problems"],
    )

    return {
        "images": len(images),
        "annotations": len(annotations),
        "faces": sum(class_counts.values()),
        "class_counts": dict(class_counts),
        "invalid_or_flagged": len(invalid_rows),
        "duplicate_rows": len(duplicate_rows),
        "metadata_dir": str(metadata_dir),
    }


def download_fmld_annotations(project_root: Path = PROJECT_ROOT) -> Path:
    """Download the FMLD annotation archive (labels only, no images)."""
    import urllib.request

    destination = (
        project_root / "data" / "raw" / "fmld" / "FMLD_annotations.zip"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(FMLD_ANNOTATIONS_URL, destination)
    return destination


def _write_csv(path: Path, rows: list[dict],
               fieldnames: list[str] | None = None) -> None:
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
