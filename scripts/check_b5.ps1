# Step B5 check. Run from the project folder:  .\scripts\check_b5.ps1
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$fail = 0
function Ok($m)  { Write-Host "  [OK]   $m" -ForegroundColor Green }
function Bad($m) { Write-Host "  [FAIL] $m" -ForegroundColor Red; $script:fail++ }

Write-Host "`n1. Virtual environment" -ForegroundColor Cyan
if (-not $env:VIRTUAL_ENV) {
    if (Test-Path ".\venv\Scripts\Activate.ps1") { . .\venv\Scripts\Activate.ps1; Ok "activated venv" }
    else { Bad "no venv found"; exit 1 }
} else { Ok "venv active" }

Write-Host "`n2. B5 files" -ForegroundColor Cyan
foreach ($f in "backend\agent\loop.py","backend\agent\tools.py","backend\database\applications.py",
               "backend\database\migrations\002_applications.sql","frontend\views\agent.py",
               "frontend\views\applications.py","tests\test_agent.py") {
    if (Test-Path $f) { Ok $f } else { Bad "missing $f" }
}

Write-Host "`n3. Imports" -ForegroundColor Cyan
python -c "import backend.agent.loop, backend.database.applications, backend.api.routes; print('imports fine')"
if ($LASTEXITCODE -eq 0) { Ok "backend imports" } else { Bad "import error (see above)" }

Write-Host "`n4. Lint (ruff)" -ForegroundColor Cyan
ruff check backend tests
if ($LASTEXITCODE -eq 0) { Ok "ruff clean" } else { Bad "ruff found problems" }

Write-Host "`n5. Tests (expect 85 passed)" -ForegroundColor Cyan
python -m pytest -q -W ignore
if ($LASTEXITCODE -eq 0) { Ok "all tests passed" } else { Bad "tests failed" }

Write-Host "`n6. Backend running?" -ForegroundColor Cyan
try {
    $h = Invoke-RestMethod http://localhost:8000/api/v1/health -TimeoutSec 5
    Ok "backend healthy (matcher: $($h.jd_matcher))"
    $routes = (Invoke-RestMethod http://localhost:8000/openapi.json -TimeoutSec 5).paths.PSObject.Properties.Name
    foreach ($r in "/api/v1/agent/run","/api/v1/applications","/api/v1/applications/{app_id}") {
        if ($routes -contains $r) { Ok "route $r" } else { Bad "route $r missing: restart the backend" }
    }
} catch { Write-Host "  [SKIP] backend not running on :8000 (start it, then re-run for this part)" -ForegroundColor Yellow }

Write-Host ""
if ($fail -eq 0) {
    Write-Host "Automatic checks passed." -ForegroundColor Green
    Write-Host "Manual part: run 002_applications.sql in Supabase, then Agent page -> job link -> Run -> Applications -> Approve."
} else { Write-Host "$fail check(s) failed. Send me the output." -ForegroundColor Red }
