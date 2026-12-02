param([Parameter(Mandatory=$true)][string]$InputCsv, [string]$RunId = 'research_001')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if ($RunId -notmatch '^[A-Za-z0-9_-]+$') { throw 'RunId must use letters, numbers, underscores or hyphens.' }
$runner = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $runner)) { throw 'First create .venv and install requirements.txt; see README.md.' }
$runDir = "runs/$RunId"
if (Test-Path -LiteralPath $runDir) { throw 'Run already exists. Use a new RunId.' }
& $runner model.py prepare --input $InputCsv --output "$runDir/prepared"
if ($LASTEXITCODE -ne 0) { throw 'Preparation failed.' }
& $runner model.py split --input "$runDir/prepared/modelling_ready.csv" --output "$runDir/splits"
if ($LASTEXITCODE -ne 0) { throw 'Splitting failed.' }
& $runner model.py train --splits "$runDir/splits" --output "$runDir/models"
if ($LASTEXITCODE -ne 0) { throw 'Training failed.' }
Write-Host "Selection complete. Review data audits and validation outputs before the separate evaluate command. Run: $runDir"
