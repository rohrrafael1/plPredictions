param([string]$AsOf = (Get-Date).ToString('yyyy-MM-dd'), [switch]$Offline)
$ErrorActionPreference = 'Stop'
$pythonPath = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pythonCommand) { throw 'Install Python and follow README.md environment setup first.' }
    $pythonPath = $pythonCommand.Source
}
$dataArgs = @('--as-of', $AsOf)
if ($Offline) { $dataArgs += '--offline' } else { $dataArgs += '--refresh' }
& $pythonPath (Join-Path $PSScriptRoot 'download_data.py') @dataArgs
if ($LASTEXITCODE -ne 0) { throw 'Data preparation failed.' }
& $pythonPath (Join-Path $PSScriptRoot 'train.py') --as-of $AsOf
if ($LASTEXITCODE -ne 0) { throw 'Training failed.' }
& $pythonPath -m unittest discover -s $PSScriptRoot
if ($LASTEXITCODE -ne 0) { throw 'Checks failed; inspect the output.' }
Write-Host 'Dashboard rebuilt. Check the displayed latest-result date before interpreting forecasts.'
