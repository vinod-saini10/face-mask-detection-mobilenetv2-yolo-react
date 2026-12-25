"""Evaluate the trained YOLO model on the held-out test split (Phase 5).

    python scripts/evaluate_yolo.py

Writes reports/yolo/test_metrics.json with precision, recall, mAP@50,
mAP@50-95 and per-class AP. These are detection metrics; do not compare
them directly with MobileNetV2 classification accuracy (Phase 6 does the
fair end-to-end comparison).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.yolo_metrics import extract_yolo_metrics
from src.training.train_yolo import (
    DATA_YAML,
    REPORTS_DIR,
    WEIGHTS_PATH,
    pick_device,
    validate_dataset,
)


def main() -> int:
    if not WEIGHTS_PATH.is_file():
        print(f"{WEIGHTS_PATH} not found. Train first: "
              "scripts\\run_phase5.ps1")
        return 1
    validate_dataset()

    from ultralytics import YOLO

    model = YOLO(str(WEIGHTS_PATH))
    results = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=640,
        batch=8,
        device=pick_device(),
        workers=2,
        project=str(REPORTS_DIR),
        name="test",
        exist_ok=True,
        plots=True,
    )
    metrics = extract_yolo_metrics(results)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "test_metrics.json"
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
