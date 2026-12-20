# Deploy the JobFit AI backend to Google Cloud Run (Step B7).
# Usage, from the project folder:  .\scripts\deploy_backend.ps1 -Project <your-gcp-project-id>
# Needs: Google Cloud CLI installed and signed in (gcloud init), billing enabled on the project.
param(
    [Parameter(Mandatory = $true)][string]$Project,
    [string]$Region = "asia-south1",          # Mumbai
    [string]$Service = "jobfit-backend"
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Get-Command gcloud -ErrorAction SilentlyContinue)) { throw "gcloud not found. Install the Google Cloud CLI first." }
if (-not (Test-Path ".env")) { throw ".env not found in the project folder." }
if (-not (Test-Path "models\jobfit-mpnet")) { Write-Warning "models\jobfit-mpnet not found: the backend will fall back to MiniLM." }

Write-Host "1/5 Project and APIs..." -ForegroundColor Cyan
gcloud config set project $Project | Out-Null
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
if ($LASTEXITCODE -ne 0) { throw "Could not enable the APIs. Is billing enabled on project $Project?" }

Write-Host "2/5 Image repository..." -ForegroundColor Cyan
$repos = gcloud artifacts repositories list --location $Region --format "value(name)"
if (-not ($repos -match "/jobfit$")) {
    gcloud artifacts repositories create jobfit --repository-format docker --location $Region --description "JobFit AI images"
}
$image = "$Region-docker.pkg.dev/$Project/jobfit/backend:latest"

Write-Host "3/5 Building the image in Cloud Build (about 8-12 minutes; uploads the 440 MB model)..." -ForegroundColor Cyan
gcloud builds submit --config cloudbuild.yaml --substitutions "_IMAGE=$image" .
if ($LASTEXITCODE -ne 0) { throw "Build failed. Scroll up for the error." }

Write-Host "4/5 Settings from .env (secrets are sent to Cloud Run, never printed or saved in the repo)..." -ForegroundColor Cyan
# Local-only settings are skipped: they mean nothing inside the container.
$skip = @("WEASYPRINT_DLL_DIRECTORIES", "JD_MATCH_MODEL", "BACKEND_URL", "API_URL", "AUTH_REDIRECT_URL", "PORT")
$envFile = Join-Path $env:TEMP "jobfit-cloudrun-env.yaml"
$lines = @()
foreach ($raw in Get-Content ".env") {
    $line = $raw.Trim()
    if (-not $line -or $line.StartsWith("#") -or -not $line.Contains("=")) { continue }
    $key, $value = $line.Split("=", 2)
    $key = $key.Trim(); $value = $value.Trim().Trim('"').Trim("'")
    if ($skip -contains $key -or -not $value) { continue }
    $lines += "${key}: '$($value.Replace("'", "''"))'"
}
[System.IO.File]::WriteAllLines($envFile, [string[]]$lines)   # UTF-8 without BOM

try {
    Write-Host "5/5 Deploying to Cloud Run..." -ForegroundColor Cyan
    # 2 GiB fits PyTorch + the fine-tuned mpnet + MiniLM + spaCy. min 0 = scales to zero when idle (free tier);
    # max 1 = cost cap. cpu-boost speeds up the cold start while models load.
    gcloud run deploy $Service --image $image --region $Region --port 8000 `
        --memory 2Gi --cpu 1 --min-instances 0 --max-instances 1 --cpu-boost --timeout 300 `
        --allow-unauthenticated --env-vars-file $envFile
    if ($LASTEXITCODE -ne 0) { throw "Deploy failed. Scroll up for the error." }
} finally {
    Remove-Item $envFile -ErrorAction SilentlyContinue   # don't leave secrets lying around
}

$url = gcloud run services describe $Service --region $Region --format "value(status.url)"
Write-Host ""
Write-Host "Backend URL: $url" -ForegroundColor Green
Write-Host "Health check (first call can take ~1 minute while models load): $url/api/v1/health"
