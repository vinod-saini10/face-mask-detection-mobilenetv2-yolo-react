"""Phase 3: arrange (optional) and generate train/val/test datasets.

Examples:
    python scripts/generate_dataset.py --kaggle-zip "C:\\Users\\you\\Downloads\\archive.zip"
    python scripts/generate_dataset.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset_generator import generate_datasets
from src.data.dataset_loader import arrange_kaggle_zip


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kaggle-zip", type=Path,
                        help="Arrange this zip first, then generate")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.kaggle_zip:
        print(json.dumps(arrange_kaggle_zip(args.kaggle_zip), indent=2))
    report = generate_datasets(seed=args.seed)
    print(json.dumps(report, indent=2))
    print("\nDone. MobileNetV2 crops: data/processed/classification/")
    print("YOLO data: data/processed/yolo/ (data.yaml inside)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
