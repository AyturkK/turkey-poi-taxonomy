[CmdletBinding()]
param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000,
    [switch]$NoReload
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$activateScript = Join-Path $repoRoot "activate_py.ps1"

if (-not (Test-Path $activateScript)) {
    throw "Activation script not found at '$activateScript'."
}

Push-Location $repoRoot
try {
    . $activateScript

    $uvicornArgs = @(
        "-m", "uvicorn",
        "poi_classifier.api.app:app",
        "--host", $BindHost,
        "--port", $Port.ToString()
    )
    if (-not $NoReload) {
        $uvicornArgs += "--reload"
        $uvicornArgs += "--reload-dir"
        $uvicornArgs += (Join-Path $repoRoot "src")
    }

    Write-Host "Starting POI Taxonomy API at http://${BindHost}:${Port} ..." -ForegroundColor Cyan
    & python @uvicornArgs
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}
finally {
    Pop-Location
}
