"""Common detection schema shared by both pipelines and the React UI."""

from __future__ import annotations

from typing import Any

CLASS_COLORS = {
    "with_mask": "#16a34a",      # green
    "without_mask": "#dc2626",   # red
    "incorrect_mask": "#f97316",  # orange
}


def validate_detection(detection: dict[str, Any]) -> dict[str, Any]:
    """Validate one detection: {x1, y1, x2, y2, class, confidence}."""
    try:
        x1, y1 = float(detection["x1"]), float(detection["y1"])
        x2, y2 = float(detection["x2"]), float(detection["y2"])
        confidence = float(detection["confidence"])
        label = str(detection["class"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid detection: {detection!r}") from exc

    if label not in CLASS_COLORS:
        raise ValueError(f"Unknown class: {label!r}")
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Bounding box must have positive width and height")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Confidence must be between 0 and 1")

    return {
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "class": label,
        "confidence": confidence,
    }
