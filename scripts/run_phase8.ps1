# Phase 8 one-click run (Windows PowerShell)
# Starts the FastAPI backend in a new window, then the React dashboard.
# Run from the project folder:
#   powershell -ExecutionPolicy Bypass -File scripts\run_phase8.ps1
# Open http://127.0.0.1:5173 in your browser. Stop with Ctrl+C.

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    throw "Node.js not found. Install it from https://nodejs.org then run again."
}

Write-Host "Starting backend in a new window (port 8000)..."
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$PWD'; .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000"

Set-Location frontend
if (-not (Test-Path "node_modules")) {
    npm install
}
Write-Host "Starting React dashboard. Open http://127.0.0.1:5173"
npm run dev -- --host 127.0.0.1 --port 5173
