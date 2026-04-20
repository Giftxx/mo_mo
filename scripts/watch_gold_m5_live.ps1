[CmdletBinding()]
param(
    [int]$Tail = 120,
    [switch]$WithErrors,
    [switch]$Raw,
    [ValidateSet("live_test", "balanced")]
    [string]$Stream = "live_test"
)

$ErrorActionPreference = "Stop"
[void](chcp.com 65001)
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

$repoRoot = Split-Path -Parent $PSScriptRoot

if ($Stream -eq "balanced") {
    $stdoutLog = Join-Path $repoRoot "artifacts\gold_m5_balanced_stdout.log"
    $stderrLog = Join-Path $repoRoot "artifacts\gold_m5_balanced_stderr.log"
} else {
    $stdoutLog = Join-Path $repoRoot "artifacts\live_test\live_signals.jsonl"
    $stderrLog = Join-Path $repoRoot "artifacts\live_test\live_errors.log"
}

if (-not (Test-Path $stdoutLog)) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $stdoutLog) | Out-Null
    New-Item -ItemType File -Force -Path $stdoutLog | Out-Null
}

Write-Host "Watching GOLD M5 live output..." -ForegroundColor Cyan
Write-Host "Stream: $Stream" -ForegroundColor DarkCyan
Write-Host "Log: $stdoutLog" -ForegroundColor DarkGray
Write-Host "Press Ctrl+C to stop watching. This does not stop the trading system." -ForegroundColor Yellow
Write-Host ""

function Format-Number {
    param(
        [Parameter(Mandatory = $false)]
        [AllowNull()]
        [object]$Value,
        [int]$Digits = 2
    )

    if ($null -eq $Value) {
        return "-"
    }

    try {
        return ([double]$Value).ToString("F$Digits")
    }
    catch {
        return "$Value"
    }
}

function Get-MarketConditionText {
    param([string]$Regime)

    $safeRegime = if ($null -eq $Regime) { "" } else { "$Regime" }
    switch ($safeRegime.ToLowerInvariant()) {
        "transition" { return "ยังไม่ชัด (TRANSITION)" }
        "sideway" { return "แกว่งในกรอบ (SIDEWAY)" }
        "trend" { return "เป็นเทรนด์ (TREND)" }
        default { return "ไม่ระบุ ($Regime)" }
    }
}

function Get-BiasText {
    param(
        [string]$Direction,
        [double]$Confidence
    )

    $pct = [math]::Round($Confidence * 100)
    $safeDirection = if ($null -eq $Direction) { "" } else { "$Direction" }
    switch ($safeDirection.ToLowerInvariant()) {
        "bullish" { return "ขาขึ้น (BUY $pct%)" }
        "bearish" { return "ขาลง (SELL $pct%)" }
        default { return "เป็นกลาง ($pct%)" }
    }
}

function Get-ActionStatusText {
    param(
        [string]$Action,
        [bool]$IsReady = $false
    )

    $safeAction = if ($null -eq $Action) { "" } else { "$Action" }
    switch ($safeAction.ToUpperInvariant()) {
        "BUY" { return "✅ เข้า BUY" }
        "SELL" { return "✅ เข้า SELL" }
        default {
            if ($IsReady) {
                return "🟡 เตรียมเข้า (READY)"
            }
            return "❌ รอ (WAIT)"
        }
    }
}

function Get-PlanTypeText {
    param($Plan)

    $side = if ($null -eq $Plan.side) { "" } else { "$($Plan.side)" }
    $trigger = if ($null -eq $Plan.trigger) { "" } else { "$($Plan.trigger)" }
    $side = $side.ToUpperInvariant()
    $trigger = $trigger.ToLowerInvariant()
    if ($trigger -eq "breakout") {
        return "$side ทะลุกรอบ (Breakout)"
    }
    return "$side ย่อตัว (Pullback)"
}

function Get-ConfirmationLines {
    param(
        $RegimeContext,
        $ForecastContext,
        $Plan
    )

    $lines = New-Object System.Collections.Generic.List[string]

    if ($Plan -and $Plan.side -eq "BUY") {
        $lines.Add("✔ แท่งเขียวกินแท่งแดงก่อนหน้า (Bullish Engulfing)")
    }
    elseif ($Plan -and $Plan.side -eq "SELL") {
        $lines.Add("✔ แท่งแดงกินแท่งเขียวก่อนหน้า (Bearish Engulfing)")
    }

    if ($ForecastContext -and $null -ne $ForecastContext.trigger) {
        $price = Format-Number -Value $ForecastContext.trigger
        if ($Plan -and $Plan.side -eq "SELL") {
            $lines.Add("✔ หรือ แท่งปิดต่ำกว่า $price")
        }
        else {
            $lines.Add("✔ หรือ แท่งปิดสูงกว่า $price")
        }
    }

    if ($lines.Count -eq 0 -and $RegimeContext -and $RegimeContext.long_confirmations) {
        foreach ($c in $RegimeContext.long_confirmations) {
            $lines.Add("✔ ยืนยันโครงสร้าง: $c")
        }
    }

    if ($lines.Count -eq 0) {
        $lines.Add("✔ รอแท่งยืนยันก่อนเข้า")
    }

    return $lines
}

function Get-ZoneDistanceContext {
    param(
        [object]$Price,
        [object]$ZoneMin,
        [object]$ZoneMax
    )

    $result = @{
        IsInZone = $false
        IsNearZone = $false
        Side = "none"
        Distance = 0.0
    }

    if ($null -eq $Price -or $null -eq $ZoneMin -or $null -eq $ZoneMax) {
        return $result
    }

    $p = [double]$Price
    $zMin = [double]$ZoneMin
    $zMax = [double]$ZoneMax

    if ($p -ge $zMin -and $p -le $zMax) {
        $result.IsInZone = $true
        $result.IsNearZone = $true
        return $result
    }

    if ($p -gt $zMax) {
        $result.Side = "above"
        $result.Distance = $p - $zMax
    }
    else {
        $result.Side = "below"
        $result.Distance = $zMin - $p
    }

    # Near zone threshold for READY mode.
    if ($result.Distance -le 0.50) {
        $result.IsNearZone = $true
    }

    return $result
}

function Format-ThaiTimestamp {
    param([object]$Timestamp)

    if ($null -eq $Timestamp) {
        return "-"
    }

    $raw = "$Timestamp"
    if ([string]::IsNullOrWhiteSpace($raw)) {
        return "-"
    }

    try {
        $dto = [DateTimeOffset]::Parse($raw, [System.Globalization.CultureInfo]::InvariantCulture)
        $thaiZone = [System.TimeZoneInfo]::FindSystemTimeZoneById("SE Asia Standard Time")
        $thaiTime = [System.TimeZoneInfo]::ConvertTime($dto, $thaiZone)
        return $thaiTime.ToString("yyyy-MM-dd HH:mm:ss 'ICT' (UTC+07)")
    }
    catch {
        try {
            $dt = [DateTime]::Parse($raw, [System.Globalization.CultureInfo]::InvariantCulture, [System.Globalization.DateTimeStyles]::AssumeUniversal)
            $thaiDt = $dt.ToUniversalTime().AddHours(7)
            return $thaiDt.ToString("yyyy-MM-dd HH:mm:ss 'ICT' (UTC+07)")
        }
        catch {
            return $raw
        }
    }
}

function Show-ReadableSummary {
    param($Payload)

    $signal = $Payload.signal
    if ($null -eq $signal) {
        Write-Host $Payload
        return
    }

    $regime = $signal.market_regime
    if ([string]::IsNullOrWhiteSpace($regime) -and $signal.regime_context) {
        $regime = $signal.regime_context.regime
    }

    $forecast = $signal.forecast_context
    $zonePlan = $signal.zone_plan_context

    $planA = if ($zonePlan) { $zonePlan.plan_a } else { $null }
    $planB = if ($zonePlan) { $zonePlan.plan_b } else { $null }

    $entryMin = if ($planA) { $planA.entry_min } else { $null }
    $entryMax = if ($planA) { $planA.entry_max } else { $null }
    $latestClose = $Payload.latest_close
    $zoneCtx = Get-ZoneDistanceContext -Price $latestClose -ZoneMin $entryMin -ZoneMax $entryMax
    $inZone = [bool]$zoneCtx.IsInZone

    $effectiveAction = if ($null -eq $signal.action) { "WAIT" } else { "$($signal.action)" }
    $isReady = ($effectiveAction.ToUpperInvariant() -eq "WAIT") -and ([bool]$zoneCtx.IsNearZone)

    $marketText = Get-MarketConditionText -Regime $regime
    $confidence = if ($forecast -and $null -ne $forecast.confidence) { [double]$forecast.confidence } else { 0 }
    $biasText = Get-BiasText -Direction $forecast.direction -Confidence $confidence
    $statusText = Get-ActionStatusText -Action $signal.action -IsReady $isReady
    $planType = if ($planA) { Get-PlanTypeText -Plan $planA } else { "รอสัญญาณ" }
    $entryText = if ($null -ne $entryMin -and $null -ne $entryMax) { "$(Format-Number $entryMin) – $(Format-Number $entryMax)" } else { "-" }
    $planASide = if ($planA -and $null -ne $planA.side) { "$($planA.side)".ToUpperInvariant() } else { "BUY" }

    $breakoutSide = if ($forecast -and $null -ne $forecast.action) { "$($forecast.action)".ToUpperInvariant() } else { $planASide }
    $breakoutLevel = if ($forecast -and $null -ne $forecast.trigger) { $forecast.trigger } else { $null }

    Write-Host "=== สรุปการเทรด ===" -ForegroundColor Cyan
    Write-Host "สภาวะตลาด: $marketText"
    Write-Host "มุมมอง: $biasText"
    Write-Host ""
    Write-Host "สถานะตอนนี้: $statusText"
    Write-Host ""
    Write-Host "---------------------" -ForegroundColor DarkGray
    Write-Host "แผน A: $planType"
    Write-Host "โซนเข้า: $entryText"
    Write-Host "---------------------" -ForegroundColor DarkGray
    Write-Host ""
    Write-Host "สถานการณ์:"
    if ($inZone) {
        Write-Host "→ ราคาอยู่ในโซนแล้ว ($(Format-Number $latestClose))"
        Write-Host "→ รอสัญญาณยืนยันภายในโซน"
    }
    else {
        $distText = (Format-Number -Value $zoneCtx.Distance)
        if ($zoneCtx.Side -eq "above") {
            Write-Host "→ ราคาอยู่เหนือโซนเล็กน้อย (+$distText)"
        }
        elseif ($zoneCtx.Side -eq "below") {
            Write-Host "→ ราคาอยู่ต่ำกว่าโซน (-$distText)"
        }
        else {
            Write-Host "→ ราคายังไม่เข้าโซน ($(Format-Number $latestClose))"
        }

        if ([bool]$zoneCtx.IsNearZone) {
            Write-Host "→ ใกล้จุดเข้าแล้ว"
        }
        else {
            Write-Host "→ ยังห่างโซนพอสมควร"
        }
    }
    Write-Host ""
    Write-Host "เงื่อนไขเข้า:"
    if ($planASide -eq "SELL") {
        Write-Host "✔ Bearish Engulfing (ภายในโซน)"
    }
    else {
        Write-Host "✔ Bullish Engulfing (ภายในโซน)"
    }

    if ($null -ne $breakoutLevel) {
        Write-Host ""
        Write-Host "---------------------" -ForegroundColor DarkGray
        Write-Host "แผน B: $breakoutSide เบรก"
        Write-Host "ระดับ: $(Format-Number $breakoutLevel)"
        Write-Host ""
        Write-Host "เงื่อนไขเข้า:"
        if ($breakoutSide -eq "SELL") {
            Write-Host "✔ แท่งปิดต่ำกว่า $(Format-Number $breakoutLevel)"
        }
        else {
            Write-Host "✔ แท่งปิดเหนือ $(Format-Number $breakoutLevel)"
        }
    }
    Write-Host ""
    Write-Host "---------------------" -ForegroundColor DarkGray
    Write-Host "สิ่งที่ต้องทำ:"
    if ($effectiveAction.ToUpperInvariant() -eq "WAIT") {
        Write-Host "❌ ยังไม่เข้า"
        if ($isReady) {
            Write-Host "🟡 เตรียมเข้าเมื่อเข้าโซน + มีสัญญาณ"
        }
        else {
            Write-Host "✅ รอให้เกิดสัญญาณก่อน"
        }
    }
    else {
        Write-Host "✅ เข้าได้ตามสัญญาณ"
    }
    Write-Host ""
    Write-Host "แผนเข้า:"
    $side = $planASide
    Write-Host "→ เข้า $side หลังมีสัญญาณ"
    if ($planA) {
        Write-Host "→ SL: $(Format-Number $planA.stop_loss)"
        Write-Host "→ TP: $(Format-Number $planA.take_profit_1) / $(Format-Number $planA.take_profit_2)"
    }
    elseif ($planB) {
        $bSide = if ($null -ne $planB.side) { "$($planB.side)".ToUpperInvariant() } else { $breakoutSide }
        Write-Host "→ เข้า $bSide หลังมีสัญญาณ"
        Write-Host "→ SL: $(Format-Number $planB.stop_loss)"
        Write-Host "→ TP: $(Format-Number $planB.take_profit_1) / $(Format-Number $planB.take_profit_2)"
    }
    Write-Host ""
    $thaiTimestamp = Format-ThaiTimestamp -Timestamp $Payload.latest_bar_timestamp
    Write-Host "เวลาแท่งล่าสุด: $thaiTimestamp" -ForegroundColor DarkGray
    Write-Host "===============================================" -ForegroundColor Cyan
    Write-Host ""
}

if ($WithErrors -and (Test-Path $stderrLog)) {
    Write-Host "Recent errors, if any:" -ForegroundColor Magenta
    Get-Content -Path $stderrLog -Encoding UTF8 -Tail 20
    Write-Host ""
}

if ($Raw) {
    Get-Content -Path $stdoutLog -Encoding UTF8 -Tail $Tail -Wait
    exit 0
}

Get-Content -Path $stdoutLog -Encoding UTF8 -Tail $Tail -Wait | ForEach-Object {
    $line = $_
    if ([string]::IsNullOrWhiteSpace($line)) {
        return
    }

    try {
        $payload = $line | ConvertFrom-Json
        Show-ReadableSummary -Payload $payload
    }
    catch {
        Write-Host $line
    }
}
