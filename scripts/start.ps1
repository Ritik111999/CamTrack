# VisionTrack AI — start script (Windows PowerShell)
$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
$BackendDir = "$RootDir/backend"
$FrontendDir = "$RootDir/frontend"

Write-Host "==> Starting VisionTrack AI" -ForegroundColor Cyan

# Backend
Set-Location $BackendDir
& "$BackendDir/.venv/Scripts/Activate.ps1"
Start-Process python -ArgumentList "-m","uvicorn","app.main:app","--host","127.0.0.1","--port","8000" -RedirectStandardOutput "$env:TEMP/visiontrack_backend.log" -RedirectStandardError "$env:TEMP/visiontrack_backend.log"
Write-Host "   Backend -> http://localhost:8000" -ForegroundColor Green
Write-Host "   API docs -> http://localhost:8000/docs" -ForegroundColor Green

# wait for backend
for ($i=0; $i -lt 30; $i++) {
  if (Invoke-RestMethod http://127.0.0.1:8000/health -ErrorAction SilentlyContinue) { break }
  Start-Sleep 1
}

# Frontend
Set-Location $FrontendDir
Start-Process npm -ArgumentList "run","dev","--","--host","127.0.0.1","--port","5173" -RedirectStandardOutput "$env:TEMP/visiontrack_frontend.log" -RedirectStandardError "$env:TEMP/visiontrack_frontend.log"
Write-Host "   Frontend -> http://localhost:5173" -ForegroundColor Green

Write-Host "==> VisionTrack AI running." -ForegroundColor Green
Write-Host "   Frontend: http://localhost:5173"
Write-Host "   Backend:  http://localhost:8000"
Write-Host "   Docs:     http://localhost:8000/docs"
