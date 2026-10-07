param(
    [string]$PythonPath = '',
    [string]$DataDirectory = '',
    [string]$OutputDirectory = ''
)
$ErrorActionPreference = 'Stop'
if (-not $PythonPath) {
    $bundledPython = Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
    if (Test-Path -LiteralPath $bundledPython) { $PythonPath = $bundledPython }
    else { $PythonPath = (Get-Command python -ErrorAction Stop).Source }
}
$workspaceDirectory = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../../../../..'))
if (-not $DataDirectory) {
    $DataDirectory = Join-Path $workspaceDirectory 'work/datasets'
}
# Keep reruns outside the deeply nested checkout to avoid Windows path-length failures.
if (-not $OutputDirectory) { $OutputDirectory = Join-Path $workspaceDirectory ('work/cf-results-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff')) }
$runDirectory = $OutputDirectory
& $PythonPath -B (Join-Path $PSScriptRoot 'test_cf.py')
if ($LASTEXITCODE -ne 0) { throw 'Mathematical checks failed.' }
& $PythonPath -B (Join-Path $PSScriptRoot 'run_cf.py') --data-dir $DataDirectory --download --output-dir $runDirectory
if ($LASTEXITCODE -ne 0) { throw 'Collaborative filtering pipeline failed.' }
