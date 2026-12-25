"""Phase 7 self-check: start the API, detect on one test image, stop.

    python scripts/check_api.py

Uses only the standard library for HTTP so it runs in the project venv.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8000"
TEST_IMAGES = (PROJECT_ROOT / "data" / "processed" / "yolo" / "test"
               / "images")


def get_json(path: str) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=10) as response:
        return json.loads(response.read())


def post_image(image_path: Path) -> dict:
    boundary = uuid.uuid4().hex
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; '
        f'filename="{image_path.name}"\r\n'
        "Content-Type: image/jpeg\r\n\r\n"
    ).encode() + image_path.read_bytes() + (
        f"\r\n--{boundary}--\r\n").encode()
    request = urllib.request.Request(
        BASE + "/api/detect/image?model=both&confidence=0.25",
        data=body, method="POST",
        headers={"Content-Type":
                 f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


def main() -> int:
    images = sorted(TEST_IMAGES.glob("*.jpg")) or sorted(
        TEST_IMAGES.glob("*.png"))
    if not images:
        print(f"No test images in {TEST_IMAGES}. Run Phase 3 first.")
        return 1
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.app.main:app",
         "--host", "127.0.0.1", "--port", "8000"],
        cwd=PROJECT_ROOT,
    )
    try:
        for _ in range(60):
            try:
                if get_json("/health")["status"] == "ok":
                    break
            except Exception:
                time.sleep(0.5)
        else:
            print("API did not start in 30 seconds.")
            return 1
        print("Health: ok")
        status = get_json("/api/models/status")
        for model in status["models"]:
            print(f"{model['name']}: {model['status']}"
                  f"{' (recommended)' if model['recommended'] else ''}")
        result = post_image(images[0])
        print(f"Image: {result['filename']} "
              f"{result['image_width']}x{result['image_height']}")
        for key, info in result["results"].items():
            print(f"{key}: {info['total_faces']} faces {info['counts']} "
                  f"in {info['latency_ms']} ms")
        print("Phase 7 API check passed.")
        return 0
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    raise SystemExit(main())
