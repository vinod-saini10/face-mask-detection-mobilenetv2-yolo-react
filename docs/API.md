# Phase 7 — FastAPI Inference API

One command on the Windows laptop:

```powershell
git pull
powershell -ExecutionPolicy Bypass -File scripts\run_phase7.ps1
```

It installs the API packages, runs an automatic check (starts the API,
detects faces in one held-out test image with both models, stops), then
starts the server. Open <http://127.0.0.1:8000/docs> to try endpoints in
the browser. Stop the server with Ctrl+C.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Service health |
| GET | `/api/classes` | Fixed classes with display colours |
| GET | `/api/models/status` | Model availability + benchmark summary |
| GET | `/api/benchmark` | Full Phase 6 benchmark report, if present |
| POST | `/api/detect/image` | Detect faces in an uploaded image |

`POST /api/detect/image` takes a multipart `file` plus query parameters
`model=yolo|mobilenet|both` (default `yolo`, the Phase 6 winner) and
`confidence` (default 0.25). Response:

```json
{
  "filename": "example.jpg",
  "image_width": 1024,
  "image_height": 768,
  "confidence_threshold": 0.25,
  "recommended_model": "pipeline_b_yolo",
  "results": {
    "yolo": {
      "detections": [
        {"x1": 100.0, "y1": 80.0, "x2": 220.0, "y2": 250.0,
         "class": "with_mask", "confidence": 0.98}
      ],
      "counts": {"with_mask": 1, "without_mask": 0,
                 "incorrect_mask": 0},
      "total_faces": 1,
      "latency_ms": 18.4
    }
  }
}
```

Rules: uploads are limited to 10 MB and must decode as a real image
(400 otherwise). If trained weights are missing on the machine, the API
returns 503 with the reason instead of inventing predictions. Models
load lazily on first use and stay cached. This is mask-compliance
detection only — no face identification.
