"""Phase 3: split arranged data and generate both training formats.

From data/raw/kaggle_face_mask/{images,annotations} this creates:

    data/processed/classification/{train,val,test}/{with_mask,without_mask,incorrect_mask}/*.jpg
    data/processed/yolo/{train,val,test}/{images,labels}/
    data/processed/yolo/data.yaml
    data/metadata/split_manifest.csv
    data/metadata/generation_report.json

Split is 70/15/15 by image, so all faces from one image stay in one split
(no leakage). Images containing the rare incorrect_mask class are spread
across splits first, then without_mask, then with_mask-only images.
"""

from __future__ import annotations

import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from src.config import PROJECT_ROOT
from src.data.annotation_converter import annotation_to_yolo, parse_voc_xml
from src.data.data_validator import IMAGE_SUFFIXES

SPLITS = ("train", "val", "test")
CLASSES = ("with_mask", "without_mask", "incorrect_mask")
CROP_MARGIN = 0.15


def split_images(items: list[dict], seed: int = 42) -> dict[str, list[dict]]:
    """Group-stratified 70/15/15 split by source image."""
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        labels = {face.label for face in item["annotation"].faces}
        if "incorrect_mask" in labels:
            key = "has_incorrect"
        elif "without_mask" in labels:
            key = "has_without"
        else:
            key = "with_only"
        groups[key].append(item)

    splits: dict[str, list[dict]] = {name: [] for name in SPLITS}
    for group in groups.values():
        rng.shuffle(group)
        n = len(group)
        n_train = round(n * 0.70)
        n_val = round(n * 0.15)
        splits["train"].extend(group[:n_train])
        splits["val"].extend(group[n_train:n_train + n_val])
        splits["test"].extend(group[n_train + n_val:])
    for split in splits.values():
        rng.shuffle(split)
    return splits


def _crop_face(image, face, margin: float = CROP_MARGIN):
    width, height = image.size
    box_w = face.x_max - face.x_min
    box_h = face.y_max - face.y_min
    x_min = max(0, int(face.x_min - box_w * margin))
    y_min = max(0, int(face.y_min - box_h * margin))
    x_max = min(width, int(face.x_max + box_w * margin))
    y_max = min(height, int(face.y_max + box_h * margin))
    return image.crop((x_min, y_min, x_max, y_max))


def generate_datasets(project_root: Path = PROJECT_ROOT,
                      seed: int = 42) -> dict:
    from PIL import Image

    raw_images = project_root / "data" / "raw" / "kaggle_face_mask" / "images"
    raw_annotations = (
        project_root / "data" / "raw" / "kaggle_face_mask" / "annotations"
    )
    if not raw_images.is_dir():
        raise FileNotFoundError(
            "Arranged data not found. Run scripts/prepare_dataset.py first."
        )

    items = []
    skipped = []
    for image_path in sorted(raw_images.iterdir()):
        if image_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        annotation_path = raw_annotations / f"{image_path.stem}.xml"
        if not annotation_path.is_file():
            skipped.append(image_path.name)
            continue
        annotation = parse_voc_xml(annotation_path)
        if not annotation.faces:
            skipped.append(image_path.name)
            continue
        items.append({"image_path": image_path, "annotation": annotation})
    if not items:
        raise ValueError("No valid image/annotation pairs found")

    splits = split_images(items, seed=seed)
    processed = project_root / "data" / "processed"
    classification_root = processed / "classification"
    yolo_root = processed / "yolo"
    for root in (classification_root, yolo_root):
        if root.exists():
            shutil.rmtree(root)

    report: dict = {"seed": seed, "skipped_images": skipped, "splits": {}}
    manifest_rows = []

    for split_name, split_items in splits.items():
        class_counts: Counter[str] = Counter()
        for class_name in CLASSES:
            (classification_root / split_name / class_name).mkdir(
                parents=True, exist_ok=True
            )
        (yolo_root / split_name / "images").mkdir(parents=True, exist_ok=True)
        (yolo_root / split_name / "labels").mkdir(parents=True, exist_ok=True)

        for item in split_items:
            image_path: Path = item["image_path"]
            annotation = item["annotation"]
            manifest_rows.append(
                {"image": image_path.name, "split": split_name,
                 "faces": len(annotation.faces)}
            )
            # YOLO format: full image + normalized label file
            shutil.copy2(
                image_path, yolo_root / split_name / "images" / image_path.name
            )
            yolo_lines = annotation_to_yolo(annotation)
            (yolo_root / split_name / "labels" / f"{image_path.stem}.txt").write_text(
                "\n".join(yolo_lines) + "\n", encoding="utf-8"
            )
            # Classification format: one crop per face
            with Image.open(image_path) as image:
                rgb = image.convert("RGB")
                for index, face in enumerate(annotation.faces):
                    class_counts[face.label] += 1
                    crop = _crop_face(rgb, face)
                    crop_name = f"{image_path.stem}_face{index}.jpg"
                    crop.save(
                        classification_root / split_name / face.label / crop_name,
                        quality=92,
                    )
        report["splits"][split_name] = {
            "images": len(split_items),
            "faces": sum(class_counts.values()),
            "faces_by_class": {name: class_counts.get(name, 0)
                               for name in CLASSES},
        }

    (yolo_root / "data.yaml").write_text(
        "# YOLO dataset — generated by scripts/generate_dataset.py\n"
        f"path: {yolo_root.as_posix()}\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n"
        "names:\n"
        "  0: with_mask\n"
        "  1: without_mask\n"
        "  2: incorrect_mask\n",
        encoding="utf-8",
    )

    metadata_dir = project_root / "data" / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    with (metadata_dir / "split_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["image", "split", "faces"])
        writer.writeheader()
        writer.writerows(sorted(manifest_rows, key=lambda row: row["image"]))
    (metadata_dir / "generation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report
