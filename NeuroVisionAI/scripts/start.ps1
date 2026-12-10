$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $PSScriptRoot
$BackendDir = Join-Path $RootDir "backend"
$FrontendDir = Join-Path $RootDir "frontend"
$PythonExe = Join-Path $BackendDir "venv\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
    Write-Error "Backend virtual environment not found at $PythonExe"
    exit 1
}

Write-Host "Starting NeuroVisionAI Backend (http://127.0.0.1:8000)..." -ForegroundColor Cyan
$backend = Start-Process `
    -FilePath $PythonExe `
    -ArgumentList "-m", "uvicorn", "app.main:app", "--reload", "--port", "8000" `
    -WorkingDirectory $BackendDir `
    -PassThru `
    -NoNewWindow

try {
    Start-Sleep -Seconds 2
    Write-Host "Starting NeuroVisionAI Frontend (http://localhost:5173)..." -ForegroundColor Green
    Write-Host "Press Ctrl+C to stop both servers." -ForegroundColor Yellow
    Push-Location $FrontendDir
    npm run dev
}
finally {
    Pop-Location -ErrorAction SilentlyContinue
    if ($backend -and -not $backend.HasExited) {
        Write-Host "`nStopping Backend server..." -ForegroundColor Cyan
        Stop-Process -Id $backend.Id -Force -ErrorAction SilentlyContinue
    }
}
