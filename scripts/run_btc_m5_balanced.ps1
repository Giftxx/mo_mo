[CmdletBinding()]
param(
    [int]$PollSeconds = 5,
    [int]$Bars = 5000,
    [string]$ModelPath,
    [switch]$PaperTrade,
    [switch]$PaperReset,
    [switch]$NoHeadless
)

$ErrorActionPreference = "Stop"

$runnerScript = Join-Path $PSScriptRoot "run_gold_m5_balanced.ps1"

$argsList = @(
    "-ExecutionPolicy", "Bypass",
    "-File", $runnerScript,
    "-PollSeconds", $PollSeconds,
    "-Bars", $Bars,
    "-Symbol", "BTCUSD",
    "-CryptoMode"
)

if (-not [string]::IsNullOrWhiteSpace($ModelPath)) {
    $argsList += @("-ModelPath", $ModelPath)
}
if ($PaperTrade) {
    $argsList += "-PaperTrade"
}
if ($PaperReset) {
    $argsList += "-PaperReset"
}
if ($NoHeadless) {
    $argsList += "-NoHeadless"
}

& powershell @argsList
exit $LASTEXITCODE
