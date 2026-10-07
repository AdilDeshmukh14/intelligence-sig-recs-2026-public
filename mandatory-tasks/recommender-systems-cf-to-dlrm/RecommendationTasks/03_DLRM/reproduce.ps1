param([string]$PythonPath = '', [string]$DataDirectory = '', [string]$CTRArtifactsDirectory = '', [string]$ArtifactsDirectory = '', [string]$OutputDirectory = '')
$ErrorActionPreference = 'Stop'
if (-not $PythonPath) {
    $bundledPython = Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
    if (Test-Path -LiteralPath $bundledPython) { $PythonPath = $bundledPython }
    else { $PythonPath = (Get-Command python -ErrorAction Stop).Source }
}
$workspaceDirectory = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../../../../..'))
$runLabel = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
if (-not $DataDirectory) { $DataDirectory = Join-Path $workspaceDirectory 'work/provided-datasets' }
if (-not $CTRArtifactsDirectory) { $CTRArtifactsDirectory = Join-Path $workspaceDirectory 'work/neural-ctr-artifacts' }
if (-not $ArtifactsDirectory) { $ArtifactsDirectory = Join-Path $workspaceDirectory "work/dlrm-artifacts-$runLabel" }
if (-not $OutputDirectory) { $OutputDirectory = Join-Path $workspaceDirectory "work/dlrm-results-$runLabel" }
& $PythonPath -B (Join-Path $PSScriptRoot 'test_dlrm.py')
if ($LASTEXITCODE -ne 0) { throw 'DLRM tests failed.' }
& $PythonPath -B (Join-Path $PSScriptRoot 'run_dlrm.py') --data-dir $DataDirectory --ctr-artifacts-dir $CTRArtifactsDirectory --artifacts-dir $ArtifactsDirectory --output-dir $OutputDirectory
if ($LASTEXITCODE -ne 0) { throw 'DLRM pipeline failed.' }
