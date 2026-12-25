# Phase 5 one-click run (Windows PowerShell)
# Installs Ultralytics YOLO, trains the detector, then tests it.
# Run from the project folder:
#   powershell -ExecutionPolicy Bypass -File scripts\run_phase5.ps1

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Test-Path ".venv")) {
    python -m venv .venv
}
& .\.venv\Scripts\python.exe -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing PyTorch with CUDA. This is a big download, please wait..."
    & .\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
}
& .\.venv\Scripts\python.exe -m pip install "ultralytics>=8.2,<9.0" Pillow PyYAML

& .\.venv\Scripts\python.exe scripts\train_yolo.py
& .\.venv\Scripts\python.exe scripts\evaluate_yolo.py

Write-Host ""
Write-Host "Phase 5 done. Send Juno the training summary and test metrics above."
