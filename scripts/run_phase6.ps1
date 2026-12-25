# Phase 6 one-click run (Windows PowerShell)
# Fair benchmark: MobileNetV2+Haar vs YOLO on the same test images.
# Run from the project folder:
#   powershell -ExecutionPolicy Bypass -File scripts\run_phase6.ps1

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Test-Path ".venv")) {
    python -m venv .venv
}
& .\.venv\Scripts\python.exe -m pip install "ultralytics>=8.2,<9.0" "opencv-python-headless>=4.9,<5.0" Pillow PyYAML

if (-not (Test-Path "weights\face_detection_yunet_2023mar.onnx")) {
    Write-Host "Downloading YuNet face detector model (small)..."
    Invoke-WebRequest -Uri "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" -OutFile "weights\face_detection_yunet_2023mar.onnx"
}
& .\.venv\Scripts\python.exe scripts\run_benchmark.py
if ($LASTEXITCODE -ne 0) { throw "Benchmark failed - see the error above." }

Write-Host ""
Write-Host "Phase 6 done. Send Juno the benchmark summary and recommendation above."
