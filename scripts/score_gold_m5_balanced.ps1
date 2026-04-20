[CmdletBinding()]
param(
    [int]$Bars = 5000,
    [string]$Symbol = "GOLD",
    [string]$ModelPath,
    [ValidateSet("balanced", "active", "aggressive_5_6", "small_port")]
    [string]$Profile = "balanced",
    [switch]$CryptoMode
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($ModelPath)) {
    $resolvedModelPath = Join-Path $repoRoot ("artifacts\{0}_M5_meta_model.joblib" -f $Symbol.ToUpper())
} else {
    $resolvedModelPath = $ModelPath
}

if (-not (Test-Path $resolvedModelPath)) {
    Write-Error ("Model file not found: {0}. Train or provide -ModelPath explicitly." -f $resolvedModelPath)
    exit 1
}

$scoreScript = Join-Path $PSScriptRoot "score_mt5_live_signal.py"

$argsList = @(
    "--model", $resolvedModelPath,
    "--symbol", $Symbol,
    "--timeframe", "M5",
    "--bars", $Bars,
    "--profile", $Profile,
    "--pretty"
)

if ($CryptoMode) {
    $argsList += "--crypto-mode"
}

& python $scoreScript @argsList
exit $LASTEXITCODE
