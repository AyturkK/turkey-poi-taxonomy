[CmdletBinding()]
param(
    [int]$Port = 5173,
    [switch]$SkipInstall
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$frontendDir = Join-Path $repoRoot "frontend"

if (-not (Test-Path $frontendDir)) {
    throw "Frontend directory not found at '$frontendDir'."
}

$npmCmd = if (Get-Command npm.cmd -ErrorAction SilentlyContinue) {
    "npm.cmd"
} elseif (Get-Command npm -ErrorAction SilentlyContinue) {
    "npm"
} else {
    throw "npm is not installed or not available in PATH."
}

Push-Location $frontendDir
try {
    if (-not $SkipInstall -and -not (Test-Path (Join-Path $frontendDir "node_modules"))) {
        Write-Host "Installing frontend dependencies (node_modules not found)..." -ForegroundColor Yellow
        & $npmCmd install
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    }

    Write-Host "Starting Vite dev server on port $Port ..." -ForegroundColor Cyan
    & $npmCmd run dev -- --port $Port
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}
finally {
    Pop-Location
}
