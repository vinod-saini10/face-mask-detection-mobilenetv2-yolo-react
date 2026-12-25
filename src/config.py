"""Configuration loading with a fixed, validated class mapping."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"
CLASS_MAPPING_PATH = PROJECT_ROOT / "config" / "class_mapping.yaml"

EXPECTED_CLASSES = {0: "with_mask", 1: "without_mask", 2: "incorrect_mask"}


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file and require a mapping at the top level."""
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return load_yaml(path)


def load_class_mapping(path: Path = CLASS_MAPPING_PATH) -> dict[int, str]:
    """Return the class mapping, refusing any order change.

    Training, inference, evaluation, and the UI must all agree on these
    indices, so a silent reorder is treated as an error, not a preference.
    """
    raw = load_yaml(path).get("classes", {})
    mapping = {int(index): str(name) for index, name in raw.items()}
    if mapping != EXPECTED_CLASSES:
        raise ValueError(
            f"Class mapping must be exactly {EXPECTED_CLASSES}, got {mapping}"
        )
    return mapping
