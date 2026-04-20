param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000,
    [string]$WebhookPath = "/line/webhook",
    [string]$ChannelSecret = "",
    [string]$LineToken = ""
)

$ErrorActionPreference = "Stop"

if ($ChannelSecret) {
    $env:LINE_CHANNEL_SECRET = $ChannelSecret
}
if ($LineToken) {
    $env:LINE_CHANNEL_ACCESS_TOKEN = $LineToken
}

if (-not $env:LINE_CHANNEL_SECRET) {
    throw "Missing LINE_CHANNEL_SECRET environment variable."
}

$root = Split-Path -Parent $PSScriptRoot
$artifacts = Join-Path $root "artifacts"
New-Item -ItemType Directory -Force -Path $artifacts | Out-Null

$receiverOut = Join-Path $artifacts "line_webhook_receiver.out.log"
$receiverErr = Join-Path $artifacts "line_webhook_receiver.err.log"
$ngrokOut = Join-Path $artifacts "ngrok.out.log"
$ngrokErr = Join-Path $artifacts "ngrok.err.log"

$receiverArgs = @(
    "-u",
    "scripts\run_line_webhook_receiver.py",
    "--host", $BindHost,
    "--port", "$Port",
    "--path", $WebhookPath
)
if ($env:LINE_CHANNEL_ACCESS_TOKEN) {
    $receiverArgs += "--auto-reply"
}
$receiver = Start-Process python -ArgumentList $receiverArgs -WorkingDirectory $root -RedirectStandardOutput $receiverOut -RedirectStandardError $receiverErr -PassThru

$ngrokArgs = @("http", "$BindHost`:$Port")
$ngrok = Start-Process ngrok -ArgumentList $ngrokArgs -WorkingDirectory $root -RedirectStandardOutput $ngrokOut -RedirectStandardError $ngrokErr -PassThru

$publicUrl = $null
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Seconds 1
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:4040/api/tunnels" -Method Get
        if ($resp.tunnels) {
            $httpsTunnel = $resp.tunnels | Where-Object { $_.public_url -like "https://*" } | Select-Object -First 1
            if ($httpsTunnel) {
                $publicUrl = $httpsTunnel.public_url
                break
            }
        }
    } catch {
    }
}

if (-not $publicUrl) {
    throw "ngrok started but no public URL was found at http://127.0.0.1:4040/api/tunnels"
}

$webhookUrl = "$publicUrl$WebhookPath"
$stackInfo = [ordered]@{
    receiver_pid = $receiver.Id
    ngrok_pid = $ngrok.Id
    host = $BindHost
    port = $Port
    webhook_path = $WebhookPath
    public_url = $publicUrl
    webhook_url = $webhookUrl
    auto_reply = [bool]$env:LINE_CHANNEL_ACCESS_TOKEN
    receiver_stdout = $receiverOut
    receiver_stderr = $receiverErr
    ngrok_stdout = $ngrokOut
    ngrok_stderr = $ngrokErr
}

$stackInfo | ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 (Join-Path $artifacts "line_webhook_stack.json")
$stackInfo | ConvertTo-Json -Depth 4
