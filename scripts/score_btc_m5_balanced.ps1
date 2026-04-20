[CmdletBinding()]
param(
    [int]$Bars = 5000,
    [string]$ModelPath
)

$ErrorActionPreference = "Stop"

$runnerScript = Join-Path $PSScriptRoot "score_gold_m5_balanced.ps1"

$argsList = @(
    "-ExecutionPolicy", "Bypass",
    "-File", $runnerScript,
    "-Bars", $Bars,
    "-Symbol", "BTCUSD",
    "-CryptoMode"
)

if (-not [string]::IsNullOrWhiteSpace($ModelPath)) {
    $argsList += @("-ModelPath", $ModelPath)
}

& powershell @argsList
exit $LASTEXITCODE
