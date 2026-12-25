"""Pipeline B — Ultralytics YOLO one-stage detection."""

from __future__ import annotations

from pathlib import Path

from src.config import PROJECT_ROOT
from src.inference.detection import Detection

WEIGHTS_PATH = PROJECT_ROOT / "weights" / "yolo_best.pt"


class YoloPipeline:
    name = "yolo11n"

    def __init__(self, weights_path: Path = WEIGHTS_PATH,
                 confidence_threshold: float = 0.25,
                 image_size: int = 640):
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"{weights_path} not found. Run Phase 5 first: "
                "scripts\\run_phase5.ps1"
            )
        import torch
        from ultralytics import YOLO

        self.confidence_threshold = confidence_threshold
        self.image_size = image_size
        self.device = "0" if torch.cuda.is_available() else "cpu"
        self.model = YOLO(str(weights_path))

    def predict(self, image_path: Path) -> list[Detection]:
        return self._run(str(image_path))

    def predict_array(self, bgr_image) -> list[Detection]:
        """Detect on an in-memory BGR frame (webcam)."""
        return self._run(bgr_image)

    def _run(self, source) -> list[Detection]:
        results = self.model.predict(
            source=source,
            conf=self.confidence_threshold,
            iou=0.45,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )
        detections = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                detections.append(Detection(
                    x1, y1, x2, y2,
                    int(box.cls[0]), float(box.conf[0]),
                ))
        return detections
