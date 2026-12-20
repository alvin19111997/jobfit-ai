# Start JobFit AI locally: backend (FastAPI :8000) and frontend (Streamlit :8501), each in its own window.
# Usage: double-click "Start JobFit.bat" in the project folder, or run  .\scripts\start_dev.ps1
$root = Split-Path -Parent $PSScriptRoot
$activate = Join-Path $root "venv\Scripts\Activate.ps1"
if (-not (Test-Path $activate)) { Write-Error "venv not found at $activate"; exit 1 }

# 1. Stop anything still running on the two ports (old windows, a crashed run).
$old = Get-NetTCPConnection -LocalPort 8000, 8501 -State Listen -ErrorAction SilentlyContinue
if ($old) {
    Write-Host "Stopping old servers on ports 8000/8501..."
    $old | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Seconds 2
}

# 2. Start each server in its own window, with a clear title.
$backend  = "`$host.UI.RawUI.WindowTitle = 'JobFit BACKEND (do not type here)'; & '$activate'; uvicorn backend.main:app --reload --port 8000"
$frontend = "`$host.UI.RawUI.WindowTitle = 'JobFit FRONTEND (do not type here)'; & '$activate'; streamlit run frontend/streamlit_app.py --server.headless true"
Start-Process powershell -WorkingDirectory $root -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $backend
Start-Process powershell -WorkingDirectory $root -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $frontend

# 3. Wait until the backend has loaded its models, then open the app.
Write-Host "Starting... the backend loads 3 models (about 30-60 s)."
$ready = $false
for ($i = 0; $i -lt 90; $i++) {
    try { Invoke-RestMethod http://localhost:8000/api/v1/health -TimeoutSec 2 | Out-Null; $ready = $true; break }
    catch { Start-Sleep -Seconds 2; Write-Host "." -NoNewline }
}
Write-Host ""
if ($ready) {
    Write-Host "Backend ready. Opening http://localhost:8501" -ForegroundColor Green
    Start-Process "http://localhost:8501"
} else {
    Write-Host "Backend did not start in 3 minutes. Look at the BACKEND window for the error." -ForegroundColor Red
}
