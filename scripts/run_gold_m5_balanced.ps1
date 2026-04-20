[CmdletBinding()]
param(
    [int]$PollSeconds = 5,
    [int]$Bars = 5000,
    [string]$Symbol = "GOLD",
    [string]$ModelPath,
    [ValidateSet("balanced", "active", "aggressive_5_6", "small_port")]
    [string]$Profile = "balanced",
    [switch]$CryptoMode,
    [switch]$PaperTrade,
    [switch]$PaperReset,
    [switch]$PaperScout,
    [switch]$NoHeadless
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"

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

$loopScript = Join-Path $PSScriptRoot "run_mt5_signal_loop.py"
$headlessScript = Join-Path $PSScriptRoot "run_mt5_signal_loop_headless.ps1"

$loopArgs = @(
    "--model", $resolvedModelPath,
    "--symbol", $Symbol,
    "--timeframe", "M5",
    "--bars", $Bars,
    "--poll-seconds", $PollSeconds,
    "--profile", $Profile,
    "--pretty"
)

if ($PaperTrade) {
    $loopArgs += "--paper-trade"
}

if ($PaperReset) {
    $loopArgs += "--paper-reset"
}

if ($PaperScout) {
    $loopArgs += "--paper-scout"
}

if ($CryptoMode) {
    $loopArgs += "--crypto-mode"
}

if ($NoHeadless) {
    & python $loopScript @loopArgs
    exit $LASTEXITCODE
}

& powershell -ExecutionPolicy Bypass -File $headlessScript @loopArgs
exit $LASTEXITCODE
