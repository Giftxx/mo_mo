[CmdletBinding()]
param(
    [int]$PollSeconds = 5,
    [int]$Bars = 5000,
    [string]$Symbol = "GOLD",
    [string]$ModelPath,
    [ValidateSet("balanced", "active", "aggressive_5_6", "small_port", "regime_v2_balanced", "policy_balanced")]
    [string]$Mode = "aggressive_5_6",
    [string]$PolicyFile,
    [string]$BlockedRegimePhases,
    [string]$BlockedSessions,
    [switch]$NoAutoPolicy,
    [switch]$LinePush,
    [string]$LineToken,
    [string]$LineTo,
    [string]$LineTokenEnv = "LINE_CHANNEL_ACCESS_TOKEN",
    [string]$LineToEnv = "LINE_TO_USER_ID",
    [switch]$ExecuteDemo,
    [double]$OrderVolume = 0.01,
    [int]$MaxOpenPositions = 1,
    [int]$OrderDeviationPoints = 30,
    [int]$MagicNumber = 900510,
    [string]$TerminalPath,
    [Nullable[int]]$Login,
    [string]$Password,
    [string]$Server,
    [switch]$PaperReset,
    [switch]$PaperScout,
    [switch]$NoHeadless
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"

$repoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($ModelPath)) {
    $resolvedModelPath = Join-Path $repoRoot ("artifacts\{0}_M5_meta_model_tuned.joblib" -f $Symbol.ToUpper())
} else {
    $resolvedModelPath = $ModelPath
}

if (-not (Test-Path $resolvedModelPath)) {
    Write-Error ("Model file not found: {0}. Train or provide -ModelPath explicitly." -f $resolvedModelPath)
    exit 1
}

$loopScript = Join-Path $PSScriptRoot "run_mt5_signal_loop.py"
$headlessScript = Join-Path $PSScriptRoot "run_mt5_signal_loop_headless.ps1"
$defaultPolicyPath = Join-Path $repoRoot "artifacts\GOLD_M5_walkforward_policy_run_policy.json"

$testDir = Join-Path $repoRoot "artifacts\live_test"
New-Item -ItemType Directory -Force -Path $testDir | Out-Null

$loopArgs = @(
    "--model", $resolvedModelPath,
    "--symbol", $Symbol,
    "--timeframe", "M5",
    "--bars", $Bars,
    "--poll-seconds", $PollSeconds,
    "--profile", $Mode,
    "--pretty",
    "--paper-trade",
    "--print-paper-metrics",
    "--log-file", (Join-Path $testDir "live_signals.jsonl"),
    "--alerts-file", (Join-Path $testDir "trade_alerts.jsonl"),
    "--paper-state-file", (Join-Path $testDir "paper_trade_state.json"),
    "--paper-journal-file", (Join-Path $testDir "paper_trade_journal.jsonl"),
    "--paper-metrics-file", (Join-Path $testDir "paper_trade_metrics.json"),
    "--paper-metrics-history-file", (Join-Path $testDir "paper_trade_metrics_history.jsonl"),
    "--execution-log-file", (Join-Path $testDir "demo_execution_events.jsonl")
)

if ($PaperReset) {
    $loopArgs += "--paper-reset"
}

if ($PaperScout) {
    $loopArgs += "--paper-scout"
}

if (-not [string]::IsNullOrWhiteSpace($BlockedRegimePhases)) {
    $loopArgs += @("--blocked-regime-phases", $BlockedRegimePhases)
}

if (-not [string]::IsNullOrWhiteSpace($BlockedSessions)) {
    $loopArgs += @("--blocked-sessions", $BlockedSessions)
}

if (-not [string]::IsNullOrWhiteSpace($PolicyFile)) {
    $loopArgs += @("--policy-file", $PolicyFile)
} elseif (-not $NoAutoPolicy -and (Test-Path $defaultPolicyPath)) {
    $loopArgs += @("--policy-file", $defaultPolicyPath)
}

if ($LinePush) {
    $loopArgs += "--line-push"
    if (-not [string]::IsNullOrWhiteSpace($LineToken)) {
        $loopArgs += @("--line-token", $LineToken)
    }
    if (-not [string]::IsNullOrWhiteSpace($LineTo)) {
        $loopArgs += @("--line-to", $LineTo)
    }
    if (-not [string]::IsNullOrWhiteSpace($LineTokenEnv)) {
        $loopArgs += @("--line-token-env", $LineTokenEnv)
    }
    if (-not [string]::IsNullOrWhiteSpace($LineToEnv)) {
        $loopArgs += @("--line-to-env", $LineToEnv)
    }
}

if ($ExecuteDemo) {
    $loopArgs += @(
        "--execute-demo",
        "--order-volume", $OrderVolume,
        "--max-open-positions", $MaxOpenPositions,
        "--order-deviation-points", $OrderDeviationPoints,
        "--magic-number", $MagicNumber
    )
}

if (-not [string]::IsNullOrWhiteSpace($TerminalPath)) {
    $loopArgs += @("--terminal-path", $TerminalPath)
}
if ($Login.HasValue) {
    $loopArgs += @("--login", [string]$Login.Value)
}
if (-not [string]::IsNullOrWhiteSpace($Password)) {
    $loopArgs += @("--password", $Password)
}
if (-not [string]::IsNullOrWhiteSpace($Server)) {
    $loopArgs += @("--server", $Server)
}

if ($NoHeadless) {
    & python $loopScript @loopArgs
    exit $LASTEXITCODE
}

& powershell -ExecutionPolicy Bypass -File $headlessScript @loopArgs
exit $LASTEXITCODE
