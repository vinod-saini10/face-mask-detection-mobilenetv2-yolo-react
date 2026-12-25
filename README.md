# Face Mask Detection — MobileNetV2 vs YOLO | React + PyTorch

**FaceMask AI Studio** is a real-time computer vision system that detects
multiple faces in images and live webcam streams and classifies mask usage
as **with mask**, **without mask**, or **incorrect mask**.

The core idea is not just "train one model". This project builds **two
independent deep-learning approaches**, trains both on the same data, and
compares them **fairly on the same held-out test images**, so the better
system is chosen from measured evidence — not confidence scores or guesses.

| Approach | Pipeline | What it tests |
|---|---|---|
| **A — Two-stage** | Face detection (YuNet) → face crop → MobileNetV2 classification | How well a dedicated classifier judges each face |
| **B — One-stage** | YOLO11n object detection (finds + classifies in one pass) | End-to-end detection speed and localization quality |

> **Status: complete and verified** on the training laptop (NVIDIA RTX
> 3050): dataset preparation, both trainings, fair benchmark, FastAPI
> image API, React dashboard, and live webcam all working.
> **Recommended model: YOLO11n** — best accuracy *and* best speed.

This is mask-wearing **compliance** detection. It does **not** identify
people or perform facial recognition.

---

## Results (verified, held-out test data)

### Fair end-to-end benchmark — the deciding test

Both complete pipelines ran on the **same 128 test images (605 faces)**,
same confidence threshold (0.25), predictions matched to ground truth by
IoU ≥ 0.5. Method: [docs/BENCHMARK.md](docs/BENCHMARK.md).

| Metric | MobileNetV2 + YuNet | YOLO11n ★ |
|---|---|---|
| Macro F1 | 0.332 | **0.725** |
| With-mask F1 | 0.444 | **0.927** |
| Without-mask F1 | 0.420 | **0.749** |
| Incorrect-mask F1 | 0.132 | **0.500** |
| Faces matched | 227 / 605 | **546 / 605** |
| Mean matched IoU | 0.581 | **0.834** |
| Speed | 35.4 FPS | **55.8 FPS** |

**Why YOLO won:** MobileNetV2 is a strong *crop classifier*, but the
two-stage pipeline must first *find* faces. Face detectors struggle on
masked/small faces (Haar matched only 7 of 605 faces; YuNet 227), so most
faces never reach the classifier. YOLO learns detection + classification
together from full images, so it finds more faces, localizes better, and
runs faster.

### Individual model results

- **MobileNetV2** (pre-cropped faces, 605 test crops): accuracy **0.939**,
  macro F1 **0.762**; F1 — with_mask 0.978, without_mask 0.886,
  incorrect_mask 0.423.
- **YOLO11n** (full images, 128 test images): mAP@50 **0.739**,
  mAP@50-95 **0.486**, precision 0.814, recall 0.676; AP@50 — with_mask
  0.953, without_mask 0.780, incorrect_mask 0.485.

> Classification accuracy and detection mAP measure different things and
> are never compared directly. Only the fair benchmark decides the winner.

---

## Features

- Multiple-face detection in **uploaded images** and **live webcam**
- Bounding boxes, labels, confidence scores (green / red / orange)
- **Pipeline A, Pipeline B, or both side by side**
- Adjustable **confidence threshold** (helps partially covered faces)
- Interactive dashboard: live backend status, animated benchmark and
  dataset charts, clickable cards, quick actions
- Model comparison, dataset analytics, evaluation, reports sections
- REST API with **Swagger** (`/docs`) and benchmark JSON (`/api/benchmark`)
- Dataset tooling: validation, duplicate report, VOC→YOLO conversion,
  leakage-safe splitting

---

## How each pipeline works

### Pipeline A — YuNet + MobileNetV2 (two-stage)

```text
Image → YuNet face detector → face boxes → crop (+15% margin)
      → resize 224×224 → ImageNet normalization → MobileNetV2 → class
```

YuNet finds faces; each crop (same margin/normalization as training) is
judged by MobileNetV2 (ImageNet-pretrained, custom 3-class head);
duplicates are removed by non-maximum suppression.

### Pipeline B — YOLO11n (one-stage)

```text
Image → YOLO11n (one network) → boxes + class + confidence
```

YOLO sees the whole image once and directly predicts every face box with
its mask class. Both pipelines return the **same format**, so API,
dashboard, and benchmark treat them identically:

```json
{"x1": 100, "y1": 80, "x2": 220, "y2": 250,
 "class": "with_mask", "confidence": 0.98}
```

---

## Dataset

**Used:** [Kaggle Face Mask Detection (Andrew MVD)](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection)
— 853 images, Pascal VOC XML boxes, Public Domain (CC0).

| Class | Faces |
|---|---|
| with_mask | 3,232 |
| without_mask | 717 |
| incorrect_mask | 123 |
| **Total** | **4,072** |

- **Split 70/15/15 by image** (597/128/128), so crops from one photo
  never leak across splits.
- Crops (MobileNetV2) and YOLO labels come from the **same annotations**
  — one source of truth.
- **Imbalance** (incorrect_mask = 3% of faces) handled with class-weighted
  loss + augmentation, not blind duplication. Augmentation: training only.

**Why this dataset, not the alternatives?**

| Source | Decision | Reason |
|---|---|---|
| Kaggle andrewmvd | ✅ Used | All 3 classes **with boxes**, clean licence, trains both pipelines |
| FMLD | Documented | 41,934 label files verified, but images come separately from MAFA + Wider Face — heavier setup |
| MaskedFace-Net | Future option | ~19 GB/part, non-commercial licence, **no boxes** — cannot train YOLO |
| Roboflow sets | Not needed | Similar small sets; Kaggle set already covers the classes |

Details: [docs/DATASET.md](docs/DATASET.md).

---

## Training

**MobileNetV2:** transfer learning (ImageNet backbone + 3-class head);
stage 1 frozen backbone (5 epochs), stage 2 fine-tune last 4 blocks;
AdamW, class-weighted cross-entropy + label smoothing, mixed precision,
early stopping, best checkpoint by **validation macro F1** (0.878) —
macro F1, not accuracy, because classes are imbalanced. Fixed class
mapping (`0=with_mask, 1=without_mask, 2=incorrect_mask`) everywhere,
never alphabetical folder order.

**YOLO11n:** pretrained weights fine-tuned at 640px, batch 8, up to 100
epochs, early stopping (stopped 63, best 48), trained from **full-image
box labels**, not crops — a detector must learn *where* faces are.

Details: [docs/TRAINING.md](docs/TRAINING.md).

---

## Technology stack — what, why, why not the alternative

| Area | Used | Why this | Why not the alternative |
|---|---|---|---|
| Frontend | **React + Vite** | Component UI, fast dev server, industry skill | Streamlit (original plan): less UI control, weaker portfolio value. Plain JS gets messy at this size |
| Backend | **FastAPI** | Async, auto Swagger, validation, WebSocket built in | Flask needs plugins for docs/WebSocket; Django is far heavier than needed |
| Webcam | **WebSocket** (JPEG → JSON) | Low-latency streaming, one connection | REST polling adds overhead per frame, feels laggy |
| Deep learning | **PyTorch + Torchvision** | Best MobileNetV2/YOLO ecosystem, easy GPU training | TensorFlow has weaker YOLO tooling; from-scratch wastes transfer learning |
| Detector B | **YOLO11n** (Ultralytics) | Fast + accurate one-stage; nano = real-time on laptop GPU | Bigger YOLO slower for small gain; Faster R-CNN much slower; SSD older/less accurate |
| Classifier A | **MobileNetV2** | Built for speed on modest hardware | ResNet50 ~10× heavier, similar crop accuracy |
| Face detector A | **YuNet** (OpenCV DNN, 232 KB) | Modern, tiny, handles masked faces | Haar failed benchmark (7/605); MediaPipe heavier dependency |
| Vision tools | **OpenCV, Pillow, NumPy** | Decode, crops, drawing, frames | — |
| Languages | **Python + JavaScript** | Python = ML ecosystem, JS = browser | React alone cannot run PyTorch — hence FastAPI |
| Version control | **Git + GitHub** | Portfolio + phase history | Weights/data stay local (large), git-ignored |

**Areas covered:** computer vision, deep learning, transfer learning,
object detection, image classification, data engineering, evaluation &
benchmarking, REST + WebSocket APIs, frontend development, GPU training.

---

## Architecture

```text
React frontend (Vite, 5173)
  ├─ Dashboard · Image Detection · Live Webcam
  └─ Comparison · Dataset · Evaluation · Reports
          │ REST (images) + WebSocket (webcam)
          ▼
FastAPI backend (8000)
  ├─ POST /api/detect/image   model=yolo|mobilenet|both
  ├─ WS   /ws/detect          live detections
  ├─ GET  /api/models/status · /api/benchmark · /api/classes
  ├─ Pipeline A: YuNet + MobileNetV2
  └─ Pipeline B: YOLO11n
```

Models load lazily and stay cached; missing weights return an honest
**503**, never invented predictions. Uploads ≤ 10 MB, must be real images.
API: [docs/API.md](docs/API.md).

---

## Run it (Windows)

Needs Python 3.12, Node.js, and trained weights in `weights/` (local only,
not in Git — train via phase scripts or copy from the training machine).

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_phase9.ps1
```

Open <http://127.0.0.1:5173> · Swagger <http://127.0.0.1:8000/docs>

Manual short commands (two terminals):

```powershell
# Terminal 1 — backend, from inside the backend folder
cd backend
python run.py

# Terminal 2 — frontend, from inside the frontend folder
cd frontend
npm run dev
```

### Reproduce from scratch

| Step | Script | Does |
|---|---|---|
| 3 | `run_phase3.ps1` | Dataset arrange, split, crops + YOLO labels |
| 4 | `run_phase4.ps1` | Train + test MobileNetV2 |
| 5 | `run_phase5.ps1` | Train + test YOLO11n |
| 6 | `run_phase6.ps1` | Fair benchmark → `reports/benchmark/` |
| 7 | `run_phase7.ps1` | API self-check + backend |
| 9 | `run_phase9.ps1` | Backend + dashboard + webcam |

Setup: [docs/SETUP.md](docs/SETUP.md).

---

## Project structure

```text
backend/app/main.py    FastAPI service (REST + WebSocket)
frontend/src/App.jsx   React dashboard (all sections)
src/data/              dataset arrange, split, augmentation
src/models/            MobileNetV2 definition
src/training/          MobileNetV2 + YOLO training
src/inference/         both pipelines, common Detection schema
src/evaluation/        metrics + fair benchmark engine
scripts/               one-click phase runners (PowerShell)
tests/                 28 unit tests
docs/                  setup · dataset · training · benchmark · API
config/                config + fixed class mapping
weights/ data/         local only (git-ignored)
```

## Testing

28 unit tests (config, conversion, splitting, benchmark matching, API
validation incl. rejecting non-images), frontend production build
verified, and every phase run for real on the training laptop — README
numbers come from those runs, not estimates.

## Limitations & future work

- **Incorrect-mask data is tiny** (123 train / 16 test faces) — more data
  is the highest-value improvement for both models.
- Partially covered faces may miss the confidence threshold live; the
  dashboard slider (try 0.10) helps.
- Small dataset (853 images); upgrade path = FMLD (MAFA + Wider Face).
- Next ideas: YOLO11s comparison, ONNX export, history export, Docker.

## Privacy

Webcam frames go only to the **local** backend. Nothing is recorded,
uploaded, or used for identification.

## Credits

Dataset: Andrew MVD / Make ML (CC0) via Kaggle · YuNet: OpenCV Zoo (MIT)
· YOLO: Ultralytics · MobileNetV2: Torchvision.

## Keywords

Computer Vision · Deep Learning · Face Mask Detection · MobileNetV2 ·
YOLO · PyTorch · OpenCV · FastAPI · React · WebSocket · Benchmarking ·
Real-Time Inference · Transfer Learning
