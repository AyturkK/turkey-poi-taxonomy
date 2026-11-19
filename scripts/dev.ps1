[CmdletBinding()]
param(
    [ValidateSet("all", "backend", "frontend")]
    [string]$Target = "all",
    [string]$BackendHost = "127.0.0.1",
    [int]$BackendPort = 8000,
    [int]$FrontendPort = 5173,
    [switch]$NoReload
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$backendScript = Join-Path $PSScriptRoot "start-backend.ps1"
$frontendScript = Join-Path $PSScriptRoot "start-frontend.ps1"

if ($Target -eq "backend") {
    & $backendScript -BindHost $BackendHost -Port $BackendPort -NoReload:$NoReload
    exit $LASTEXITCODE
}

if ($Target -eq "frontend") {
    & $frontendScript -Port $FrontendPort
    exit $LASTEXITCODE
}

$shellExe = (Get-Process -Id $PID).Path
$backendArgs = @(
    "-NoProfile",
    "-ExecutionPolicy", "Bypass",
    "-File", $backendScript,
    "-BindHost", $BackendHost,
    "-Port", $BackendPort.ToString()
)
if ($NoReload) {
    $backendArgs += "-NoReload"
}

Write-Host "Launching backend in background process..." -ForegroundColor Cyan
$backendProc = Start-Process -FilePath $shellExe -ArgumentList $backendArgs -PassThru -NoNewWindow

try {
    & $frontendScript -Port $FrontendPort
}
finally {
    if ($null -ne $backendProc -and -not $backendProc.HasExited) {
        Write-Host "`nStopping backend process (PID $($backendProc.Id))..." -ForegroundColor Yellow
        Stop-Process -Id $backendProc.Id -Force -ErrorAction SilentlyContinue
    }
}
