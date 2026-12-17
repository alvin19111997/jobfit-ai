# Start JobFit AI locally: backend (FastAPI :8000) and frontend (Streamlit :8501), each in its own window.
# Usage, from the project root:  .\scripts\start_dev.ps1
$root = Split-Path -Parent $PSScriptRoot
$activate = Join-Path $root "venv\Scripts\Activate.ps1"
if (-not (Test-Path $activate)) { Write-Error "venv not found at $activate"; exit 1 }
$backend  = "& '$activate'; uvicorn backend.main:app --reload --port 8000"
$frontend = "& '$activate'; streamlit run frontend/streamlit_app.py"
Start-Process powershell -WorkingDirectory $root -ArgumentList "-NoExit", "-Command", $backend
Start-Process powershell -WorkingDirectory $root -ArgumentList "-NoExit", "-Command", $frontend
Write-Host "Backend:  http://localhost:8000/api/v1/health  (first start takes ~20 s: loading 3 models)"
Write-Host "Frontend: http://localhost:8501"
