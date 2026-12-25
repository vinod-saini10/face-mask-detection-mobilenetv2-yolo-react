"""Face-crop dataset with the project's fixed class mapping.

Deliberately not ImageFolder: alphabetical folder order would give
incorrect_mask=0, with_mask=1, without_mask=2, which breaks the fixed
mapping used everywhere else (0=with, 1=without, 2=incorrect).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

CLASS_TO_ID = {"with_mask": 0, "without_mask": 1, "incorrect_mask": 2}
ID_TO_CLASS = {value: key for key, value in CLASS_TO_ID.items()}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_crop_samples(split_dir: Path) -> list[tuple[Path, int]]:
    samples: list[tuple[Path, int]] = []
    for class_name, class_id in CLASS_TO_ID.items():
        class_dir = split_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() in IMAGE_SUFFIXES:
                samples.append((path, class_id))
    if not samples:
        raise ValueError(f"No crop images found in {split_dir}")
    return samples


def class_counts(samples: list[tuple[Path, int]]) -> dict[str, int]:
    counter = Counter(label for _, label in samples)
    return {name: counter.get(class_id, 0)
            for name, class_id in CLASS_TO_ID.items()}


def class_weights(samples: list[tuple[Path, int]]) -> list[float]:
    """Inverse-frequency weights, normalized to mean 1."""
    counts = class_counts(samples)
    total = sum(counts.values())
    weights = []
    for class_name in CLASS_TO_ID:
        count = counts[class_name]
        weights.append(total / (len(CLASS_TO_ID) * count) if count else 0.0)
    mean = sum(weights) / len(weights)
    return [weight / mean for weight in weights]


class FaceCropDataset:
    """Minimal torch Dataset over (path, label) samples."""

    def __init__(self, samples: list[tuple[Path, int]], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        from PIL import Image

        path, label = self.samples[index]
        with Image.open(path) as image:
            rgb = image.convert("RGB")
        if self.transform is not None:
            rgb = self.transform(rgb)
        return rgb, label
