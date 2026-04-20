$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$stackPath = Join-Path $root "artifacts\line_webhook_stack.json"

if (-not (Test-Path $stackPath)) {
    throw "Stack metadata not found: $stackPath"
}

$stack = Get-Content $stackPath -Raw | ConvertFrom-Json

foreach ($pidValue in @($stack.receiver_pid, $stack.ngrok_pid)) {
    if ($pidValue) {
        try {
            Stop-Process -Id $pidValue -Force -ErrorAction Stop
        } catch {
        }
    }
}

[ordered]@{
    stopped = $true
    receiver_pid = $stack.receiver_pid
    ngrok_pid = $stack.ngrok_pid
} | ConvertTo-Json -Depth 3
