"""FastAPI inference service for FaceMask AI Studio.

Phase 7 scope: image-upload detection for both pipelines. YOLO is the
default/recommended model from the Phase 6 benchmark (macro F1 0.725,
55.8 FPS vs MobileNetV2+YuNet 0.332, 35.4 FPS). Models load lazily on
first use and are cached; missing weights return an honest 503 instead
of invented predictions. Webcam streaming arrives in a later phase.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
from pathlib import Path

from fastapi import (FastAPI, File, HTTPException, Query, UploadFile,
                     WebSocket, WebSocketDisconnect)
from fastapi.middleware.cors import CORSMiddleware

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CLASSES = [
    {"id": 0, "name": "with_mask", "display_name": "With Mask",
     "color": "#16a34a"},
    {"id": 1, "name": "without_mask", "display_name": "Without Mask",
     "color": "#dc2626"},
    {"id": 2, "name": "incorrect_mask", "display_name": "Incorrect Mask",
     "color": "#f97316"},
]
MODELS = [
    {"id": "pipeline_a_mobilenetv2", "key": "mobilenet",
     "name": "Pipeline A — YuNet + MobileNetV2",
     "weights_path": "weights/mobilenetv2_best.pth",
     "extra_path": "weights/face_detection_yunet_2023mar.onnx"},
    {"id": "pipeline_b_yolo", "key": "yolo",
     "name": "Pipeline B — YOLO11n Object Detection",
     "weights_path": "weights/yolo_best.pt", "extra_path": None},
]
RECOMMENDED_MODEL = "pipeline_b_yolo"
BENCHMARK_SUMMARY = {
    "test_images": 128, "test_faces": 605,
    "mobilenetv2_yunet": {"macro_f1": 0.332, "fps": 35.37},
    "yolo11n": {"macro_f1": 0.7251, "fps": 55.77},
    "recommended_model": "yolo11n",
}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

app = FastAPI(title="FaceMask AI Studio API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"], allow_headers=["*"],
)
_pipelines: dict = {}
_lock = threading.Lock()


def _model_available(model: dict) -> bool:
    if not (PROJECT_ROOT / model["weights_path"]).is_file():
        return False
    return not model["extra_path"] or (
        PROJECT_ROOT / model["extra_path"]).is_file()


def _get_pipeline(key: str, confidence: float):
    cache_key = (key, confidence)
    with _lock:
        if cache_key not in _pipelines:
            try:
                if key == "yolo":
                    from src.inference.yolo_pipeline import YoloPipeline
                    _pipelines[cache_key] = YoloPipeline(
                        confidence_threshold=confidence)
                else:
                    from src.inference.mobilenet_pipeline import (
                        MobileNetPipeline)
                    _pipelines[cache_key] = MobileNetPipeline(
                        confidence_threshold=confidence)
            except FileNotFoundError as error:
                raise HTTPException(status_code=503, detail=str(error))
        return _pipelines[cache_key]


@app.get("/")
def root() -> dict:
    return {"service": "FaceMask AI Studio API", "status": "running",
            "phase": 7, "recommended_model": RECOMMENDED_MODEL}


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
        available = _model_available(model)
        models.append({
            "id": model["id"], "key": model["key"], "name": model["name"],
            "weights_path": model["weights_path"],
            "available": available,
            "status": "ready" if available else "model_not_available",
            "recommended": model["id"] == RECOMMENDED_MODEL,
        })
    return {"models": models, "benchmark_required": False,
            "recommended_model": RECOMMENDED_MODEL,
            "benchmark": BENCHMARK_SUMMARY,
            "message": "YOLO recommended from the Phase 6 fair benchmark."}


@app.get("/api/benchmark")
def benchmark() -> dict:
    report = PROJECT_ROOT / "reports" / "benchmark" / "benchmark.json"
    if report.is_file():
        return json.loads(report.read_text(encoding="utf-8"))
    return {"status": "not_run_on_this_machine",
            "summary": BENCHMARK_SUMMARY}


@app.post("/api/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    model: str = Query("yolo", pattern="^(yolo|mobilenet|both)$"),
    confidence: float = Query(0.25, ge=0.05, le=0.95),
) -> dict:
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413,
                            detail="Image is larger than 10 MB.")
    if not data:
        raise HTTPException(status_code=400, detail="Empty upload.")
    from PIL import Image, UnidentifiedImageError

    suffix = Path(file.filename or "upload.jpg").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        suffix = ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)
    try:
        try:
            with Image.open(tmp_path) as image:
                image.verify()
            with Image.open(tmp_path) as image:
                width, height = image.size
        except (UnidentifiedImageError, OSError):
            raise HTTPException(status_code=400,
                                detail="Upload is not a valid image.")
        keys = ["yolo", "mobilenet"] if model == "both" else [model]
        results = {}
        for key in keys:
            pipeline = _get_pipeline(key, confidence)
            started = time.perf_counter()
            with _lock:
                detections = pipeline.predict(tmp_path)
            counts = {c["name"]: 0 for c in CLASSES}
            for detection in detections:
                counts[detection.class_name] += 1
            results[key] = {
                "detections": [d.to_dict() for d in detections],
                "counts": counts,
                "total_faces": len(detections),
                "latency_ms": round(
                    (time.perf_counter() - started) * 1000, 2),
            }
        return {"filename": file.filename, "image_width": width,
                "image_height": height,
                "confidence_threshold": confidence,
                "recommended_model": RECOMMENDED_MODEL,
                "results": results}
    finally:
        tmp_path.unlink(missing_ok=True)


@app.websocket("/ws/detect")
async def detect_websocket(websocket: WebSocket,
                           model: str = "yolo",
                           confidence: float = 0.25) -> None:
    """Live webcam: client sends JPEG frames, server returns detections."""
    if model not in {"yolo", "mobilenet"}:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    try:
        pipeline = _get_pipeline(model, confidence)
    except HTTPException as error:
        await websocket.send_json({"error": error.detail})
        await websocket.close(code=1011)
        return
    import cv2
    import numpy as np

    try:
        while True:
            data = await websocket.receive_bytes()
            frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8),
                                 cv2.IMREAD_COLOR)
            if frame is None:
                await websocket.send_json({"error": "Invalid frame."})
                continue
            started = time.perf_counter()
            with _lock:
                detections = pipeline.predict_array(frame)
            counts = {c["name"]: 0 for c in CLASSES}
            for detection in detections:
                counts[detection.class_name] += 1
            await websocket.send_json({
                "model": model,
                "frame_width": int(frame.shape[1]),
                "frame_height": int(frame.shape[0]),
                "detections": [d.to_dict() for d in detections],
                "counts": counts,
                "total_faces": len(detections),
                "latency_ms": round(
                    (time.perf_counter() - started) * 1000, 2),
            })
    except WebSocketDisconnect:
        pass
