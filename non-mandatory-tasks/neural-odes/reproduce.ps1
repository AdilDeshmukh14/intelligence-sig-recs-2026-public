param([string]$PythonPath = '', [string]$OutputDirectory = '', [string]$ArtifactsDirectory = '')
$ErrorActionPreference = 'Stop'
if (-not $PythonPath) {
    $bundled = Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
    if (Test-Path -LiteralPath $bundled) { $PythonPath = $bundled }
    else { $PythonPath = (Get-Command python).Source }
}
$workspaceDirectory = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../../..'))
$runLabel = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
if (-not $OutputDirectory) { $OutputDirectory = Join-Path $workspaceDirectory "work/ode-results-$runLabel" }
if (-not $ArtifactsDirectory) { $ArtifactsDirectory = Join-Path $workspaceDirectory "work/ode-artifacts-$runLabel" }
& $PythonPath -B (Join-Path $PSScriptRoot 'test_ode.py')
if ($LASTEXITCODE -ne 0) { throw 'Neural ODE tests failed.' }
& $PythonPath -B (Join-Path $PSScriptRoot 'run.py') --output-dir $OutputDirectory --artifacts-dir $ArtifactsDirectory
if ($LASTEXITCODE -ne 0) { throw 'Neural ODE experiment failed.' }
Write-Output "Results: $OutputDirectory"
