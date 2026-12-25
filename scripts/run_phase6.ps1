# Phase 6 one-click run (Windows PowerShell)
# Fair benchmark: MobileNetV2+Haar vs YOLO on the same test images.
# Run from the project folder:
#   powershell -ExecutionPolicy Bypass -File scripts\run_phase6.ps1

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Test-Path ".venv")) {
    python -m venv .venv
}
& .\.venv\Scripts\python.exe -m pip install "ultralytics>=8.2,<9.0" opencv-python-headless Pillow PyYAML

& .\.venv\Scripts\python.exe scripts\run_benchmark.py

Write-Host ""
Write-Host "Phase 6 done. Send Juno the benchmark summary and recommendation above."
