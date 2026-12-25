# Phase 7 one-click run (Windows PowerShell)
# Installs API packages, runs an automatic API check on one test image,
# then starts the backend server. Stop it with Ctrl+C.
# Run from the project folder:
#   powershell -ExecutionPolicy Bypass -File scripts\run_phase7.ps1

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Test-Path ".venv")) {
    python -m venv .venv
}
& .\.venv\Scripts\python.exe -m pip install "fastapi>=0.111,<1.0" "uvicorn[standard]>=0.30,<1.0" python-multipart "ultralytics>=8.2,<9.0" "opencv-python-headless>=4.9,<5.0" Pillow PyYAML

if (-not (Test-Path "weights\face_detection_yunet_2023mar.onnx")) {
    Write-Host "Downloading YuNet face detector model (small)..."
    Invoke-WebRequest -Uri "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" -OutFile "weights\face_detection_yunet_2023mar.onnx"
}

& .\.venv\Scripts\python.exe scripts\check_api.py
if ($LASTEXITCODE -ne 0) { throw "Phase 7 API check failed - see the error above." }

Write-Host ""
Write-Host "Starting backend. Open http://127.0.0.1:8000/docs in your browser."
Write-Host "Press Ctrl+C to stop."
& .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
