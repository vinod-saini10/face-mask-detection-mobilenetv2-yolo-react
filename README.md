# Face Mask Detection — MobileNetV2 vs YOLO | React + PyTorch

**FaceMask AI Studio** is a real-time computer vision system for detecting multiple faces and classifying mask usage as **with mask**, **without mask**, or **incorrect mask**.

It compares two independent deep-learning approaches on the same held-out test data:

| Approach | Pipeline | Strength to verify |
|---|---|---|
| **A — Two-stage** | Face detection → face crop → MobileNetV2 classification | Classification quality per face |
| **B — One-stage** | YOLO object detection | End-to-end speed and localization |

"> Status: Phase 4 complete on the training laptop (RTX 3050). MobileNetV2 held-out test (605 face crops): accuracy 0.939, macro F1 0.762; per-class F1 — with_mask 0.978, without_mask 0.886, incorrect_mask 0.423 (only 16 test faces, so this class is still weak). Phase 5 YOLO training is also complete (early stopping at epoch 63, best epoch 48): held-out test (128 images, 605 faces) mAP@50 0.739, mAP@50-95 0.486, precision 0.814, recall 0.676; per-class AP@50 — with_mask 0.953, without_mask 0.780, incorrect_mask 0.485. Phase 6 fair end-to-end benchmark complete (same 128 test images, IoU>=0.5 matching): YOLO11n macro F1 0.725 at 55.8 FPS vs MobileNetV2+YuNet macro F1 0.332 at 35.4 FPS (Haar baseline 0.018). **Recommended model: YOLO11n** — best accuracy and best speed; method and full table in [docs/BENCHMARK.md](docs/BENCHMARK.md). Phase 7 FastAPI image-detection API is ready (`scripts/run_phase7.ps1`, [docs/API.md](docs/API.md)). Setup: [docs/SETUP.md](docs/SETUP.md) · Dataset: [docs/DATASET.md](docs/DATASET.md) · Training: [docs/TRAINING.md](docs/TRAINING.md).

## Planned features

- Multiple-face detection in uploaded images and live webcam streams
- Bounding boxes, class labels, and confidence scores
- Pipeline A, Pipeline B, and side-by-side comparison modes
- Fair benchmarking: macro F1, per-class recall, mAP, latency, and FPS
- Dataset cleaning, duplicate detection, and annotation conversion
- CSV detection and benchmark report export

## Technology stack

- **Frontend:** React, Vite
- **Backend API:** FastAPI, WebSocket streaming for webcam inference
- **Deep learning:** Python, PyTorch, Torchvision, Ultralytics YOLO, MobileNetV2
- **Computer vision:** OpenCV, NumPy, Pillow
- **Data and evaluation:** Pandas, Albumentations, scikit-learn, ImageHash, Matplotlib, Plotly
- **Optimization:** ONNX, ONNX Runtime, CUDA where available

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
