# First-time Windows PowerShell setup for Loxi-Edit on Modal
$ErrorActionPreference = "Stop"

$ProjectDir = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectDir

Write-Host "=== Loxi-Edit Windows First-Time Modal Setup ===" -ForegroundColor Cyan

if (-not (Test-Path ".\.venv")) {
    python -m venv .venv
}

.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt

Write-Host "`nOpening browser to authenticate Modal..." -ForegroundColor Yellow
.\.venv\Scripts\python.exe -u -m modal token new

Write-Host "`nPre-downloading Loxi-Edit weights to Modal Volume (one-time)..." -ForegroundColor Yellow
.\.venv\Scripts\python.exe -u -m modal run modal_app.py::download_weights

Write-Host "`nSetup complete! You can now launch the Loxi-Edit Desktop app." -ForegroundColor Green
