$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

Write-Host "ML pipeline runner" -ForegroundColor Cyan
Write-Host "Project: $ProjectRoot"

$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "Creating virtual environment..." -ForegroundColor Cyan

    if ((Test-Path ".venv") -and -not (Test-Path $VenvPython)) {
        Remove-Item -Recurse -Force ".venv"
    }

    if (Get-Command python -ErrorAction SilentlyContinue) {
        & python -m venv .venv
    }
    elseif (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3 -m venv .venv
    }
    else {
        throw "Python was not found. Install Python 3.11+ and try again."
    }

    if (-not (Test-Path $VenvPython)) {
        throw "Virtual environment was not created correctly."
    }
}

if (-not (Test-Path ".env")) {
    Write-Host "Creating .env from .env.example..." -ForegroundColor Cyan
    Copy-Item ".env.example" ".env"
}

Write-Host "Installing dependencies..." -ForegroundColor Cyan
& $VenvPython -m pip install --upgrade pip
& $VenvPython -m pip install -r requirements.txt

Write-Host "Running tests..." -ForegroundColor Cyan
& $VenvPython -m pytest

Write-Host "Running full ML pipeline..." -ForegroundColor Cyan
& $VenvPython -m src.pipeline

Write-Host ""
Write-Host "Done." -ForegroundColor Green
Write-Host "Raw data:       data/raw/raw.csv"
Write-Host "Cleaned data:   data/processed/cleaned.csv"
Write-Host "Model:          models/model.joblib"
Write-Host "Metrics report: reports/metrics.json"
