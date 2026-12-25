# Phase 3 one-click run (Windows PowerShell)
# The Kaggle zip stays in your Downloads folder. Do not unzip it.
# Run from the project folder:
#   powershell -ExecutionPolicy Bypass -File scripts\run_phase3.ps1

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

# Find the newest zip in Downloads
$downloads = Join-Path $env:USERPROFILE "Downloads"
$zip = Get-ChildItem $downloads -Filter *.zip |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1
if (-not $zip) {
    Write-Host "No zip found in Downloads. Download the Kaggle dataset first."
    exit 1
}
Write-Host "Using zip: $($zip.FullName)"

# Python environment
if (-not (Test-Path ".venv")) {
    python -m venv .venv
}
& .\.venv\Scripts\python.exe -m pip install --quiet Pillow PyYAML

# Arrange + generate train/val/test for MobileNetV2 and YOLO
& .\.venv\Scripts\python.exe scripts\generate_dataset.py --kaggle-zip $zip.FullName

Write-Host ""
Write-Host "Phase 3 done. Send Juno a photo of the summary above."
