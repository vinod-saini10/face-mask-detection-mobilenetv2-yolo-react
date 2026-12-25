"""Arrange the starter dataset and download FMLD annotations.

Examples (from the project folder):
    python scripts/prepare_dataset.py --kaggle-zip "C:\\Users\\you\\Downloads\\archive.zip"
    python scripts/prepare_dataset.py --download-fmld-annotations
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset_loader import arrange_kaggle_zip, download_fmld_annotations


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kaggle-zip", type=Path,
                        help="Path to the downloaded Kaggle dataset zip")
    parser.add_argument("--download-fmld-annotations", action="store_true",
                        help="Download FMLD_annotations.zip into data/raw/fmld/")
    args = parser.parse_args()

    if args.kaggle_zip:
        summary = arrange_kaggle_zip(args.kaggle_zip)
        print(json.dumps(summary, indent=2))
        print("\nReports are in data/metadata/. Images stay local, not in Git.")
    if args.download_fmld_annotations:
        path = download_fmld_annotations()
        print(f"FMLD annotations saved to {path}")
        print("Note: FMLD images come separately from MAFA and Wider Face.")
    if not args.kaggle_zip and not args.download_fmld_annotations:
        parser.print_help()
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
