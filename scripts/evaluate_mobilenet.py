"""Evaluate the best MobileNetV2 checkpoint on the test split.

    python scripts/evaluate_mobilenet.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJECT_ROOT
from src.data.augmentation import build_eval_transforms
from src.data.classification_dataset import FaceCropDataset, list_crop_samples
from src.evaluation.classification_metrics import classification_metrics
from src.models.mobilenetv2 import build_mobilenetv2


def main() -> int:
    import torch
    from torch.utils.data import DataLoader

    checkpoint_path = PROJECT_ROOT / "weights" / "mobilenetv2_best.pth"
    if not checkpoint_path.is_file():
        print("No checkpoint found. Train first: python scripts/train_mobilenet.py")
        return 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device,
                            weights_only=False)
    model = build_mobilenetv2(pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    samples = list_crop_samples(
        PROJECT_ROOT / "data" / "processed" / "classification" / "test"
    )
    loader = DataLoader(
        FaceCropDataset(samples, build_eval_transforms()),
        batch_size=32, shuffle=False,
    )
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            y_true.extend(labels.tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())

    metrics = classification_metrics(y_true, y_pred)
    print(json.dumps(metrics, indent=2))
    report_path = PROJECT_ROOT / "reports" / "mobilenetv2" / "test_metrics.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
