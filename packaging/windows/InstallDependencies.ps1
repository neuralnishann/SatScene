$ErrorActionPreference = "Stop"
$AppRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Uv = Join-Path $AppRoot "uv.exe"
$VenvPython = Join-Path $AppRoot ".venv\Scripts\python.exe"
$Source = Join-Path $AppRoot "source"

Write-Host "Setting up a private Python 3.12 runtime..."
& $Uv venv --python 3.12 (Join-Path $AppRoot ".venv")
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "Downloading SatScene Studio packages. This needs an internet connection and may take several minutes..."
& $Uv pip install --python $VenvPython --require-hashes --requirements (Join-Path $Source "requirements-installer.lock")
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

& $Uv pip install --python $VenvPython --no-deps --no-build-isolation --editable $Source
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "SatScene Studio dependencies are installed."
