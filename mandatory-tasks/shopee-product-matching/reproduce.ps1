param([string]$DataDirectory = '', [string]$PythonPath = '', [string]$ArtifactsDirectory = '', [string]$OutputDirectory = '')
$ErrorActionPreference = 'Stop'
if (-not $PythonPath) {
    $bundled = Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
    if (Test-Path -LiteralPath $bundled) { $PythonPath = $bundled }
    else { $PythonPath = (Get-Command python).Source }
}
$workspaceDirectory = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../../..'))
$runLabel = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
if (-not $DataDirectory) { $DataDirectory = Join-Path $workspaceDirectory 'work/shopee-data' }
if (-not $ArtifactsDirectory) { $ArtifactsDirectory = Join-Path $workspaceDirectory "work/shopee-artifacts-$runLabel" }
if (-not $OutputDirectory) { $OutputDirectory = Join-Path $workspaceDirectory "work/shopee-results-$runLabel" }
& $PythonPath -B (Join-Path $PSScriptRoot 'src/test_matching.py')
if ($LASTEXITCODE -ne 0) { throw 'Shopee tests failed.' }
& $PythonPath -B (Join-Path $PSScriptRoot 'src/run.py') --data-dir $DataDirectory --artifacts-dir $ArtifactsDirectory --output-dir $OutputDirectory
if ($LASTEXITCODE -ne 0) { throw 'Shopee run failed.' }
Write-Output "Results: $OutputDirectory"
