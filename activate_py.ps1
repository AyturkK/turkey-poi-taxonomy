$localVenv = Join-Path $PSScriptRoot ".venv\Scripts\Activate.ps1"

if (Test-Path $localVenv) {
    . $localVenv
}
else {
    Write-Warning "Python virtual environment not found at '$localVenv'."
}
