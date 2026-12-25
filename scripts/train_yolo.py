"""Train YOLO (Phase 5). Run after Phase 3.

    python scripts/train_yolo.py
    python scripts/train_yolo.py --epochs 100 --batch-size 8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.train_yolo import train_yolo


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="yolo11n.pt",
                        help="Pretrained nano detector to fine-tune")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--patience", type=int, default=15)
    args = parser.parse_args()
    train_yolo(
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        patience=args.patience,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
