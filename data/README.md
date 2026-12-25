# Data

Dataset files are **not** committed to Git.

**Where to download and how the data is arranged:**
see [docs/DATASET.md](../docs/DATASET.md).

Short version:

1. Download the Kaggle Face Mask Detection zip (853 images, 3 classes).
2. Run `python scripts/prepare_dataset.py --kaggle-zip <path-to-zip>`.
3. Images and XML annotations land in `data/raw/kaggle_face_mask/`,
   and audit reports land in `data/metadata/`.
