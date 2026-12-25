# Face Mask Detection — MobileNetV2 vs YOLO | React + PyTorch

**FaceMask AI Studio** is a real-time computer vision system for detecting multiple faces and classifying mask usage as **with mask**, **without mask**, or **incorrect mask**.

It compares two independent deep-learning approaches on the same held-out test data:

| Approach | Pipeline | Strength to verify |
|---|---|---|
| **A — Two-stage** | Face detection → face crop → MobileNetV2 classification | Classification quality per face |
| **B — One-stage** | YOLO object detection | End-to-end speed and localization |

> Status: **complete and verified on the training laptop (RTX 3050)** — dataset preparation, both model trainings, fair benchmark, FastAPI image API, React dashboard, and live webcam detection all working. MobileNetV2 held-out test (605 face crops): accuracy 0.939, macro F1 0.762. YOLO11n held-out test (128 images, 605 faces): mAP@50 0.739, mAP@50-95 0.486. Phase 6 fair end-to-end benchmark: YOLO11n macro F1 0.725 at 55.8 FPS vs MobileNetV2+YuNet 0.332 at 35.4 FPS. **Recommended model: YOLO11n** — best accuracy and best speed ([docs/BENCHMARK.md](docs/BENCHMARK.md)). Known limitation: incorrect-mask data is very small (16 test faces), so that class is the weakest for both models; partially covered faces may need a lower confidence threshold in live webcam mode.

## Features

- Multiple-face detection in uploaded images and live webcam streams
- Bounding boxes, class labels, and confidence scores
- Pipeline A, Pipeline B, and side-by-side comparison modes
- Fair benchmarking: macro F1, per-class recall, mAP, latency, and FPS
- Dataset cleaning, duplicate detection, and annotation conversion
- Benchmark report JSON via the API (`/api/benchmark`) and Swagger docs (`/docs`)

## Technology stack

- **Frontend:** React, Vite
- **Backend API:** FastAPI, WebSocket streaming for webcam inference
- **Deep learning:** Python, PyTorch, Torchvision, Ultralytics YOLO, MobileNetV2
- **Computer vision:** OpenCV, NumPy, Pillow
- **Data and evaluation:** custom split/validation tooling, IoU-matched benchmark, CUDA where available

## Run it (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_phase9.ps1
```

Starts the FastAPI backend (port 8000) and React dashboard
(http://127.0.0.1:5173) with image detection and live webcam.
Trained weights live in `weights/` on the training machine and are not
committed to Git. Setup: [docs/SETUP.md](docs/SETUP.md) · Dataset:
[docs/DATASET.md](docs/DATASET.md) · Training:
[docs/TRAINING.md](docs/TRAINING.md) · API: [docs/API.md](docs/API.md).

## Architecture

```text
React frontend
  ├─ Image upload
  ├─ Live webcam
  └─ Model comparison dashboard
          │  REST + WebSocket
          ▼
FastAPI backend
  ├─ Pipeline A: face detector + MobileNetV2
  ├─ Pipeline B: YOLO detector
  └─ Evaluation and benchmarking engine
```

This is a mask-wearing compliance project. It does **not** identify people or perform facial recognition.

## Development phases

1. Repository, architecture, and project setup
2. Dataset audit, licensing check, cleaning, and annotation conversion
3. Classification and YOLO dataset generation
4. MobileNetV2 training
5. YOLO training
6. Fair evaluation and runtime benchmarking
7. FastAPI inference services
8. React dashboard
9. Live webcam streaming
10. Model comparison and recommendation
11. Optimization and robustness testing
12. Documentation, tests, and final delivery

## Keywords

Computer Vision · Deep Learning · Face Mask Detection · MobileNetV2 · YOLO · PyTorch · OpenCV · FastAPI · React · Model Benchmarking · Real-Time Inference
