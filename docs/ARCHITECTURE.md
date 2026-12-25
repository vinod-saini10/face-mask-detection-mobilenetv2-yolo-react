# Architecture Decision

## Frontend change

The original specification named Streamlit. Per the project owner's instruction on 25 December 2026, the frontend is **React** instead.

React cannot run the PyTorch/YOLO models by itself, so the system is split into:

- `frontend/` — React + Vite dashboard, image upload, webcam capture, comparison views
- `backend/` — FastAPI service exposing REST endpoints for image inference and a WebSocket for live webcam frames
- `src/` — dataset, training, inference, and evaluation modules shared by the backend and training scripts

## Common detection result

Both pipelines return the same schema so the React UI and the benchmark engine can compare them fairly:

```json
{
  "x1": 100,
  "y1": 80,
  "x2": 220,
  "y2": 250,
  "class": "with_mask",
  "confidence": 0.98
}
```

Class mapping is fixed everywhere (training, inference, UI):

- `0` — `with_mask`
- `1` — `without_mask`
- `2` — `incorrect_mask`

## Honesty rules

- No fabricated dataset statistics, accuracy, FPS, or benchmark results.
- No fake model weights. If weights are missing, the UI shows a model-not-available state.
- The winning model is chosen from held-out ground-truth evaluation, never from confidence scores alone.
