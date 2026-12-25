"""Common detection schema shared by both pipelines and the API."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import EXPECTED_CLASSES


@dataclass(frozen=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int
    confidence: float

    @property
    def class_name(self) -> str:
        return EXPECTED_CLASSES[self.class_id]

    def to_dict(self) -> dict:
        return {
            "x1": round(self.x1, 1),
            "y1": round(self.y1, 1),
            "x2": round(self.x2, 1),
            "y2": round(self.y2, 1),
            "class": self.class_name,
            "confidence": round(self.confidence, 4),
        }


def iou(a: Detection, b: Detection) -> float:
    """Intersection over union of two boxes."""
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0
