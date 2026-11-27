param(
    [ValidateRange(1, 65535)][int]$Port = 8000
)

$ProjectPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $ProjectPython)) {
    throw 'Create the Python virtual environment and install requirements.txt. See README.md.'
}
if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'frontend/dist/index.html'))) {
    throw 'Build the frontend first. See README.md.'
}

Push-Location -LiteralPath $PSScriptRoot
try {
    Write-Host "Aggregate Lab opens at http://127.0.0.1:$Port/ (Ctrl+C stops it)."
    & $ProjectPython -m uvicorn backend.main:app --host 127.0.0.1 --port $Port
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
