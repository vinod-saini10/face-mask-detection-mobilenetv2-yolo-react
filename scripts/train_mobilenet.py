"""Train MobileNetV2 (Phase 4). Run after Phase 3.

    python scripts/train_mobilenet.py
    python scripts/train_mobilenet.py --epochs 30 --batch-size 32
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.train_mobilenet import train_mobilenet


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--freeze-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--patience", type=int, default=7)
    args = parser.parse_args()
    train_mobilenet(
        epochs=args.epochs,
        freeze_epochs=args.freeze_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        patience=args.patience,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
