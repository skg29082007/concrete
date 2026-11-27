$ErrorActionPreference = 'Stop'
$ProjectRoot = $PSScriptRoot
$Runtime = Join-Path $ProjectRoot 'data/crowded-packages'
$ModelFolder = Join-Path $ProjectRoot 'models'
$Weights = Join-Path $ModelFolder 'IG2_coarse_grains.220425'
$Python = Join-Path $ProjectRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw 'Set up Aggregate Lab using README.md first.'
}
New-Item -Path $Runtime, $ModelFolder -ItemType Directory -Force | Out-Null
$ModelUrl = 'https://zenodo.org/records/15728186/files/IG2_coarse_grains.220425?download=1'
& curl.exe -fLsS $ModelUrl -o $Weights
if ($LASTEXITCODE -ne 0 -or (Get-FileHash -LiteralPath $Weights -Algorithm MD5).Hash -ne 'D2DF30B1B5AD1E4758417A47DC744BD4') {
    throw 'The downloaded ImageGrains weights could not be verified.'
}
& $Python -m pip --disable-pip-version-check install --only-binary=:all: --target $Runtime torch==2.8.0
if ($LASTEXITCODE -ne 0) {
    throw 'The crowded-photo dependencies did not install successfully.'
}
# The Cellpose 3 wheel's NumPy metadata predates the app's Python 3.13 environment.
& $Python -m pip --disable-pip-version-check install --no-deps --target $Runtime cellpose==3.1.1.2
if ($LASTEXITCODE -ne 0) {
    throw 'Cellpose did not install successfully.'
}
Push-Location -LiteralPath $ProjectRoot
try {
    & $Python -c 'from backend.crowded import load_crowded_detector; assert load_crowded_detector() is not None'
    if ($LASTEXITCODE -ne 0) {
        throw 'The detector could not be loaded. Check the Python output above.'
    }
} finally {
    Pop-Location
}
Write-Output 'Crowded-photo detection is ready. Restart Aggregate Lab to load it.'
