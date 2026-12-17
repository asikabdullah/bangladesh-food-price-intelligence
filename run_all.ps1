$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Py = Join-Path $Root ".venv\Scripts\python.exe"
$ApiJob = Start-Process -FilePath $Py -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8002" -PassThru
Write-Host "FastAPI started (PID $($ApiJob.Id)) at http://127.0.0.1:8002/docs"

try {
    & $Py -m streamlit run dashboard/app.py --server.port 8502
}
finally {
    if (-not $ApiJob.HasExited) {
        Stop-Process -Id $ApiJob.Id -Force
    }
}
