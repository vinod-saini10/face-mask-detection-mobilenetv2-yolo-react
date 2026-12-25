"""Phase 5 — YOLO training (Pipeline B).

Trains a lightweight pretrained YOLO detector on the Phase 3 YOLO dataset
(full images + normalized boxes) for the fixed classes:
    0: with_mask, 1: without_mask, 2: incorrect_mask

Ultralytics is imported lazily so dataset validation and unit tests run
without it installed. No metrics are claimed here; real numbers come from
the training run and scripts/evaluate_yolo.py on the held-out test split.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from src.config import EXPECTED_CLASSES, PROJECT_ROOT

YOLO_ROOT = PROJECT_ROOT / "data" / "processed" / "yolo"
DATA_YAML = YOLO_ROOT / "data.yaml"
WEIGHTS_PATH = PROJECT_ROOT / "weights" / "yolo_best.pt"
REPORTS_DIR = PROJECT_ROOT / "reports" / "yolo"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def count_split(root: Path, split: str) -> dict:
    """Count images and labelled faces per class for one split.

    Raises ValueError on a malformed label line, an unknown class id, or
    coordinates outside [0, 1], so bad labels fail before training starts.
    """
    images_dir = root / split / "images"
    labels_dir = root / split / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(
            f"Missing {split} images/labels under {root}. "
            "Run Phase 3 first: scripts\\run_phase3.ps1"
        )
    images = [p for p in images_dir.iterdir()
              if p.suffix.lower() in IMAGE_SUFFIXES]
    faces = {name: 0 for name in EXPECTED_CLASSES.values()}
    labelled = 0
    for label_file in labels_dir.glob("*.txt"):
        lines = [ln.strip() for ln in
                 label_file.read_text(encoding="utf-8").splitlines()
                 if ln.strip()]
        if lines:
            labelled += 1
        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f"{label_file.name}: bad label line {line!r}")
            class_id = int(parts[0])
            if class_id not in EXPECTED_CLASSES:
                raise ValueError(
                    f"{label_file.name}: class id {class_id} not in "
                    f"{sorted(EXPECTED_CLASSES)}"
                )
            coords = [float(value) for value in parts[1:]]
            if any(value < 0.0 or value > 1.0 for value in coords):
                raise ValueError(
                    f"{label_file.name}: coordinates outside [0, 1]: {line!r}"
                )
            faces[EXPECTED_CLASSES[class_id]] += 1
    return {"images": len(images), "labelled_images": labelled,
            "faces": faces}


def validate_dataset(root: Path = YOLO_ROOT) -> dict:
    """Validate data.yaml and all three splits; return per-split counts."""
    data_yaml = root / "data.yaml"
    if not data_yaml.is_file():
        raise FileNotFoundError(
            f"{data_yaml} not found. Run Phase 3 first: "
            "scripts\\run_phase3.ps1"
        )
    counts = {split: count_split(root, split)
              for split in ("train", "val", "test")}
    for split, info in counts.items():
        if info["images"] == 0:
            raise ValueError(f"No images in the {split} split under {root}")
    return counts


def pick_device() -> str:
    """Return '0' when CUDA is available, else 'cpu'."""
    try:
        import torch

        if torch.cuda.is_available():
            print(f"Device: cuda ({torch.cuda.get_device_name(0)})")
            return "0"
    except ImportError:
        pass
    print("Device: cpu (CUDA not available — training will be slow)")
    return "cpu"


def train_yolo(
    model_name: str = "yolo11n.pt",
    epochs: int = 100,
    batch_size: int = 8,
    image_size: int = 640,
    patience: int = 15,
    seed: int = 42,
) -> dict:
    counts = validate_dataset()
    for split, info in counts.items():
        print(f"{split}: {info['images']} images, faces {info['faces']}")
    if counts["train"]["faces"]["incorrect_mask"] < 100:
        print("Note: incorrect_mask is rare in train; per-class AP for it "
              "will be noisy. More incorrect-mask data is the real fix.")

    from ultralytics import YOLO

    device = pick_device()
    model = YOLO(model_name)  # pretrained nano detector, downloaded once
    started = time.time()
    results = model.train(
        data=str(DATA_YAML),
        epochs=epochs,
        batch=batch_size,
        imgsz=image_size,
        patience=patience,          # early stopping on val fitness
        seed=seed,
        device=device,
        workers=2,                  # safe on Windows
        project=str(REPORTS_DIR),
        name="train",
        exist_ok=True,
        plots=True,
        val=True,
        close_mosaic=10,            # clean final epochs
        copy_paste=0.1,             # mild help for the rare class
    )
    seconds = round(time.time() - started, 1)

    best = Path(results.save_dir) / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"Training finished but {best} is missing")
    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(best, WEIGHTS_PATH)

    summary = {
        "base_model": model_name,
        "device": device,
        "epochs_requested": epochs,
        "batch_size": batch_size,
        "image_size": image_size,
        "patience": patience,
        "seed": seed,
        "training_seconds": seconds,
        "dataset_counts": counts,
        "best_checkpoint": str(WEIGHTS_PATH),
        "run_dir": str(results.save_dir),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return summary
