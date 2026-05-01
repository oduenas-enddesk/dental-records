$ErrorActionPreference = "Stop"

Set-Location -Path $PSScriptRoot

$pythonBin = $env:PYTHON_BIN
if (-not $pythonBin) { $pythonBin = "python" }

$venvDir = ".venv"
$activate = Join-Path $venvDir "Scripts\Activate.ps1"

if (-not (Test-Path $activate)) {
    Write-Host "> Creating virtualenv at $venvDir"
    & $pythonBin -m venv $venvDir
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Failed to create virtualenv. Make sure Python 3.10+ is installed and on PATH."
        exit 1
    }
}

. $activate

Write-Host "> Upgrading pip"
python -m pip install --upgrade pip --quiet

Write-Host "> Installing requirements"
pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    Write-Error "Failed to install requirements."
    exit 1
}

$port = $env:PORT
if (-not $port) { $port = "7860" }

Write-Host ""
Write-Host "Ready. Open: http://localhost:$port"
Write-Host "First /segment call will download best_model.pth (~614 MB) into .\models\"
Write-Host ""

python -m uvicorn app:app --host 0.0.0.0 --port $port
