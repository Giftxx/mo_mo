[CmdletBinding()]
param(
    [string]$DataPath = "data/raw/GOLD_M5.parquet",
    [string]$Symbol = "GOLD",
    [int]$Folds = 3,
    [int]$MinTrainRows = 400,
    [ValidateSet("balanced","active")]
    [string]$Profile = "balanced"
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"

$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

$suffix = if ($Profile -eq "balanced") { "main_only" } else { "main_only_$Profile" }
$outputTrades = Join-Path $repoRoot ("artifacts\GOLD_M5_walkforward_replay_{0}_trades.csv" -f $suffix)
$outputSummary = Join-Path $repoRoot ("artifacts\GOLD_M5_walkforward_replay_{0}_summary.json" -f $suffix)
$outputEvents = Join-Path $repoRoot ("artifacts\GOLD_M5_walkforward_replay_{0}_events.jsonl" -f $suffix)
$scriptPath = Join-Path $PSScriptRoot "walkforward_replay_m5_m1.py"

& python $scriptPath `
    --data-m5 $DataPath `
    --symbol $Symbol `
    --profile $Profile `
    --folds $Folds `
    --min-train-rows $MinTrainRows `
    --output-trades $outputTrades `
    --output-summary $outputSummary `
    --output-events $outputEvents

exit $LASTEXITCODE
