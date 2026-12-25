"""Exact (SHA-256) and near-duplicate (average hash) detection.

Duplicates are reported, never auto-deleted: two similar faces can be
genuinely different people.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def average_hash(path: Path, size: int = 8) -> str:
    """Small perceptual hash: grayscale, shrink, compare to the mean."""
    from PIL import Image

    with Image.open(path) as image:
        small = image.convert("L").resize((size, size))
        pixels = list(small.getdata())
    mean = sum(pixels) / len(pixels)
    bits = "".join("1" if pixel > mean else "0" for pixel in pixels)
    return f"{int(bits, 2):0{size * size // 4}x}"


def find_duplicates(paths: list[Path]) -> list[dict]:
    """Return report rows for exact and near duplicates."""
    by_hash: dict[str, list[Path]] = defaultdict(list)
    by_average: dict[str, list[Path]] = defaultdict(list)
    for path in paths:
        by_hash[sha256_of(path)].append(path)
        try:
            by_average[average_hash(path)].append(path)
        except Exception:
            continue  # unreadable images are the validator's report

    rows: list[dict] = []
    for digest, group in by_hash.items():
        if len(group) > 1:
            for path in group:
                rows.append(
                    {"image_path": str(path), "duplicate_type": "exact",
                     "group_key": digest, "group_size": len(group)}
                )
    exact_paths = {row["image_path"] for row in rows}
    for digest, group in by_average.items():
        if len(group) > 1:
            for path in group:
                if str(path) not in exact_paths:
                    rows.append(
                        {"image_path": str(path), "duplicate_type": "near",
                         "group_key": digest, "group_size": len(group)}
                    )
    return rows
