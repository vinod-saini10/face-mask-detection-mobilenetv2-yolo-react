# Phase 1 one-click check: creates .venv if needed, installs the light
# backend dependencies, and runs the unit tests.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    py -3.12 -m venv .venv
}

& .\.venv\Scripts\python.exe -m pip install --quiet -r backend\requirements.txt httpx
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v

Write-Host ""
Write-Host "Phase 1 check finished. If all tests say OK, Phase 1 works on this laptop."
