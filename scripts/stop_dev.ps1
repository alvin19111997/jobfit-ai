# Stop JobFit AI: frees ports 8000 (backend) and 8501 (frontend).
$p = Get-NetTCPConnection -LocalPort 8000, 8501 -State Listen -ErrorAction SilentlyContinue
if ($p) { $p | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }; Write-Host "JobFit stopped." }
else { Write-Host "Nothing was running." }
