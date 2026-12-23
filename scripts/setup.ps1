# VisionTrack AI — setup script (Windows PowerShell)
$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
$BackendDir = "$RootDir/backend"
$FrontendDir = "$RootDir/frontend"

Write-Host "==> VisionTrack AI setup" -ForegroundColor Cyan
Write-Host "==> Creating storage directories"
New-Item -ItemType Directory -Force -Path "$RootDir/storage/database" | Out-Null
New-Item -ItemType Directory -Force -Path "$RootDir/storage/uploads" | Out-Null
New-Item -ItemType Directory -Force -Path "$RootDir/storage/exports" | Out-Null
New-Item -ItemType Directory -Force -Path "$RootDir/storage/models" | Out-Null

Write-Host "==> Backend Python virtual environment"
if (!(Test-Path "$BackendDir/.venv")) {
  python -m venv "$BackendDir/.venv"
}
& "$BackendDir/.venv/Scripts/Activate.ps1"
python -m pip install --upgrade pip
python -m pip install -r "$BackendDir/requirements.txt"

Write-Host "==> Environment file"
if (!(Test-Path "$BackendDir/.env")) {
  Copy-Item "$BackendDir/.env.example" "$BackendDir/.env"
  Write-Host "   Created backend/.env from .env.example"
}

Write-Host "==> Frontend dependencies"
Set-Location $FrontendDir
npm install

Write-Host "==> Setup complete.`nRun: .\scripts\start.ps1" -ForegroundColor Green
