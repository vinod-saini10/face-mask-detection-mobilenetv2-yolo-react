"""FastAPI service for FaceMask AI Studio.

Phase 1 scope: health, class list, and honest model-availability status.
Image and webcam inference endpoints arrive with the inference phases;
until trained weights exist, the API reports models as unavailable
instead of inventing predictions or metrics.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLASSES = [
    {"id": 0, "name": "with_mask", "display_name": "With Mask", "color": "#16a34a"},
    {"id": 1, "name": "without_mask", "display_name": "Without Mask", "color": "#dc2626"},
    {"id": 2, "name": "incorrect_mask", "display_name": "Incorrect Mask", "color": "#f97316"},
]

MODELS = [
    {
        "id": "pipeline_a_mobilenetv2",
        "name": "Pipeline A — Face Detection + MobileNetV2",
        "weights_path": "weights/mobilenetv2_best.pth",
    },
    {
        "id": "pipeline_b_yolo",
        "name": "Pipeline B — YOLO Object Detection",
        "weights_path": "weights/yolo_best.pt",
    },
]

app = FastAPI(title="FaceMask AI Studio API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict:
    return {"service": "FaceMask AI Studio API", "status": "running", "phase": 1}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/classes")
def classes() -> dict:
    return {"classes": CLASSES}


@app.get("/api/models/status")
def models_status() -> dict:
    models = []
    for model in MODELS:
        weights = PROJECT_ROOT / model["weights_path"]
        models.append(
            {
                **model,
                "available": weights.is_file(),
                "status": "ready" if weights.is_file() else "model_not_available",
            }
        )
    return {
        "models": models,
        "benchmark_required": True,
        "recommended_model": None,
        "message": "Benchmark required — no verified winner yet.",
    }
