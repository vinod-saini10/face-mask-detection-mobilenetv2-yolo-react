"""Pipeline A — Haar face detection + MobileNetV2 classification.

Baseline two-stage approach from the project plan. Crops use the same 15%
margin and ImageNet normalization as Phase 3/4 training, so the classifier
sees the same kind of input it was trained on.
"""

from __future__ import annotations

from pathlib import Path

from src.config import PROJECT_ROOT
from src.inference.detection import Detection, iou

WEIGHTS_PATH = PROJECT_ROOT / "weights" / "mobilenetv2_best.pth"
CROP_MARGIN = 0.15


def _nms(detections: list[Detection], iou_threshold: float = 0.4
         ) -> list[Detection]:
    kept: list[Detection] = []
    for det in sorted(detections, key=lambda d: -d.confidence):
        if all(iou(det, other) < iou_threshold for other in kept):
            kept.append(det)
    return kept


class MobileNetPipeline:
    name = "mobilenetv2_haar"

    def __init__(self, weights_path: Path = WEIGHTS_PATH,
                 confidence_threshold: float = 0.25):
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"{weights_path} not found. Run Phase 4 first: "
                "scripts\\run_phase4.ps1"
            )
        import cv2
        import torch

        from src.data.augmentation import build_eval_transforms
        from src.models.mobilenetv2 import build_mobilenetv2

        self._cv2 = cv2
        self._torch = torch
        self.confidence_threshold = confidence_threshold
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(weights_path, map_location=self.device,
                                weights_only=False)
        self.model = build_mobilenetv2(pretrained=False).to(self.device)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.transform = build_eval_transforms()
        if not hasattr(cv2, "CascadeClassifier"):
            raise RuntimeError(
                "This OpenCV version has no Haar CascadeClassifier. "
                "Install OpenCV 4.x: pip install "
                "\"opencv-python-headless>=4.9,<5.0\""
            )
        cascade_path = (Path(cv2.data.haarcascades)
                        / "haarcascade_frontalface_default.xml")
        self.face_detector = cv2.CascadeClassifier(str(cascade_path))
        if self.face_detector.empty():
            raise RuntimeError(f"Could not load Haar cascade: {cascade_path}")

    def predict(self, image_path: Path) -> list[Detection]:
        from PIL import Image

        cv2, torch = self._cv2, self._torch
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            raise ValueError(f"Could not read image: {image_path}")
        height, width = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        faces = self.face_detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        if len(faces) == 0:
            return []

        rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        boxes, crops = [], []
        for x, y, w, h in faces:
            margin_x, margin_y = w * CROP_MARGIN, h * CROP_MARGIN
            x1 = max(0.0, x - margin_x)
            y1 = max(0.0, y - margin_y)
            x2 = min(float(width), x + w + margin_x)
            y2 = min(float(height), y + h + margin_y)
            boxes.append((x1, y1, x2, y2))
            crops.append(self.transform(rgb.crop((x1, y1, x2, y2))))

        batch = torch.stack(crops).to(self.device)
        with torch.no_grad():
            probabilities = torch.softmax(self.model(batch), dim=1).cpu()
        detections = []
        for (x1, y1, x2, y2), probs in zip(boxes, probabilities):
            confidence, class_id = probs.max(dim=0)
            if float(confidence) >= self.confidence_threshold:
                detections.append(Detection(
                    x1, y1, x2, y2, int(class_id), float(confidence)))
        return _nms(detections)
