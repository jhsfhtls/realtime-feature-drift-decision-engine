#Requires -Version 5.1
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$VenvDir = Join-Path $RepoRoot ".venv"

if (-not (Test-Path (Join-Path $VenvDir "Scripts\python.exe"))) {
    Write-Host "[rfd-bootstrap] Creating isolated .venv..."
    python -m venv $VenvDir
}

$PythonExe = Join-Path $VenvDir "Scripts\python.exe"
$PipExe = Join-Path $VenvDir "Scripts\pip.exe"
$RuffExe = Join-Path $VenvDir "Scripts\ruff.exe"
$MypyExe = Join-Path $VenvDir "Scripts\mypy.exe"
$PytestExe = Join-Path $VenvDir "Scripts\pytest.exe"

Write-Host "[rfd-bootstrap] Installing pinned dependencies from pyproject.toml..."
& $PythonExe -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $PipExe install -e "$RepoRoot[dev]"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$DatasetDir = Join-Path (Join-Path $HOME ".rfd-engine") "datasets"
New-Item -ItemType Directory -Force -Path $DatasetDir | Out-Null

Write-Host "[rfd-bootstrap] Generating deterministic synthetic dataset (seed=42)..."
& $PythonExe (Join-Path $RepoRoot "scripts\generate_temporal_events.py") --seed 42 --output-dir $DatasetDir
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[rfd-bootstrap] Running quality & smoke checks..."
Push-Location $RepoRoot
try {
    & $RuffExe check .
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $MypyExe --strict src tests scripts
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $PytestExe tests/unit/test_contracts.py -q
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
finally {
    Pop-Location
}

Write-Host "[rfd-bootstrap] Bootstrap complete. State isolated at $HOME\.rfd-engine"
