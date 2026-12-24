# First-time Windows PowerShell setup for Miloxi on Modal
$ErrorActionPreference = "Stop"

$VenvDir = Join-Path $env:USERPROFILE ".loxi-edit\venv"
$VenvPy  = Join-Path $VenvDir "Scripts\python.exe"

Write-Host "=== Miloxi Windows First-Time Modal Setup ===" -ForegroundColor Cyan

if (-not (Test-Path $VenvPy)) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $VenvDir) | Out-Null
    python -m venv $VenvDir
}

& $VenvPy -m pip install --upgrade pip
& $VenvPy -m pip install "modal>=0.73.0"

Write-Host "`nOpening browser to authenticate Modal..." -ForegroundColor Yellow
& $VenvPy -u -m modal token new

Write-Host "`nSetup complete! You can now launch Miloxi." -ForegroundColor Green
