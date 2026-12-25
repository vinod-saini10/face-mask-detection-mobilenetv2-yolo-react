# Dataset — where to download, how it is arranged

Short answer: **you download one zip from Kaggle. One script arranges
everything.** Images stay on your laptop and are never committed to GitHub.

## Step 1 — Download the starter dataset (853 images)

1. Open the [Kaggle Face Mask Detection dataset](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection).
2. Sign in to Kaggle (free account) and click **Download**.
3. You get one zip file in your Downloads folder. Do not unzip it yourself.

This dataset has 853 images, 3 classes (`with_mask`, `without_mask`,
`mask_weared_incorrect`), and a Pascal VOC XML annotation with face
bounding boxes for every image. Licence on Kaggle: Public Domain (CC0).
Credit: Make ML Mask Dataset, via Andrew MVD on Kaggle.

## Step 2 — Run one command

From the project folder, with the virtual environment active
(see [SETUP.md](SETUP.md)):

```powershell
pip install Pillow PyYAML
python scripts\prepare_dataset.py --kaggle-zip "C:\Users\YOUR_NAME\Downloads\archive.zip"
```

Use your real zip path. The script then:

- extracts the zip safely,
- copies images and annotations into the layout below,
- checks every image and bounding box,
- finds exact and near duplicates (report only — nothing is deleted),
- writes the four report files in `data\metadata\`,
- prints a summary: image count, face count, and faces per class.

## How the data is arranged

```text
data/
  raw/
    kaggle_face_mask/
      images/          853 original images, unchanged
      annotations/     853 XML files, one per image
    fmld/              FMLD annotations (Step 3)
  interim/             temporary extraction, safe to delete
  processed/           Phase 3: MobileNetV2 crops + YOLO format
  metadata/
    dataset_metadata.csv      one row per annotated face
    class_distribution.csv    faces per class
    duplicate_report.csv      exact and near duplicates
    invalid_images.csv        corrupted images, missing/bad annotations
```

Class names are standardized everywhere:
`mask_weared_incorrect` becomes `incorrect_mask`, and the fixed mapping is
`0 = with_mask`, `1 = without_mask`, `2 = incorrect_mask`.

## Step 3 — Main dataset for real training: FMLD

The Kaggle set is small, so the main training data is
[FMLD (Face Mask Label Dataset)](https://github.com/borutb-fri/FMLD):
41,934 images and 63,072 annotated faces in the same 3 classes, with
bounding boxes. Two honest warnings:

- FMLD gives **annotations only**. The images come separately from the
  MAFA and Wider Face datasets, so joining them is Phase 3 work.
- The `incorrect_mask` class is very small in FMLD (1,528 faces), so we
  balance it later with a subset of
  [MaskedFace-Net](https://github.com/cabani/MaskedFace-Net)
  (correctly/incorrectly masked faces, CC BY-NC-SA 4.0, non-commercial,
  about 19 GB per part — we will use only a small subset, for the
  MobileNetV2 classifier only, because it has no bounding boxes).

Download the FMLD annotations with:

```powershell
python scripts\prepare_dataset.py --download-fmld-annotations
```

## Phase 3 — Make the training data (one command)

Keep the zip in your **Downloads** folder. Do not move it. Do not unzip it.

In PowerShell, inside the project folder:

```powershell
git pull
powershell -ExecutionPolicy Bypass -File scripts\run_phase3.ps1
```

The script finds the newest zip in Downloads, arranges it, and creates:

```text
data/processed/classification/train|val|test/with_mask|without_mask|incorrect_mask/*.jpg
data/processed/yolo/train|val|test/images + labels, and data.yaml
data/metadata/split_manifest.csv
data/metadata/generation_report.json
```

Split is 70% train, 15% validation, 15% test, by image, so faces from
one image never leak into two splits. Send Juno a photo of the summary.

## Rules

- Never commit dataset images, zips, or weights to GitHub (`.gitignore`
  already blocks them).
- Original downloads stay unchanged in `data/raw/`.
- Duplicates and invalid images are reported, never silently deleted.
- Every source, licence, and attribution is recorded in this file before
  the data is used for training.
