$localVenv = Join-Path $PSScriptRoot ".venv\Scripts\Activate.ps1"
$fallbackVenv = "D:\Projects\okul\graduation_project_antigravity\.venv\Scripts\Activate.ps1"

if (Test-Path $localVenv) {
    . $localVenv
} elseif (Test-Path $fallbackVenv) {
    . $fallbackVenv
} else {
    Write-Warning "Python virtual environment not found at '$localVenv' or '$fallbackVenv'."
}

$env:PYTHONPATH = Join-Path $PSScriptRoot "src"
