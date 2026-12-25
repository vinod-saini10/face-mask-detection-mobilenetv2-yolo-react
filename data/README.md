# Data

Dataset files are **not** committed to Git. Phase 2 will document each source
dataset, its licence, and attribution here before any download is used.

Planned layout (created locally, git-ignored):

```text
data/
  raw/          original downloads, unchanged
  interim/      extracted images, converted annotations
  processed/    classification crops + YOLO detection format
  metadata/     dataset_metadata.csv, class_distribution.csv,
                duplicate_report.csv, invalid_images.csv
```
