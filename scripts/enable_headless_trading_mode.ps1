[CmdletBinding()]
param(
    [ValidateRange(0, 1440)]
    [int]$AcDisplayMinutes = 5,

    [ValidateRange(0, 1440)]
    [int]$DcDisplayMinutes = 5,

    [switch]$IncludeBattery,

    [switch]$RefreshBackup
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$artifactsDir = Join-Path $repoRoot "artifacts"
$backupPath = Join-Path $artifactsDir "power_profile_backup.json"
$snapshotPath = Join-Path $artifactsDir "power_profile_current_snapshot.json"

New-Item -ItemType Directory -Force -Path $artifactsDir | Out-Null

function Get-ActiveSchemeGuid {
    $raw = powercfg /GETACTIVESCHEME | Out-String
    if ($raw -match "Power Scheme GUID:\s+([a-f0-9-]+)") {
        return $Matches[1]
    }

    throw "Could not determine active power scheme."
}

function Get-SettingIndices {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Subgroup,

        [Parameter(Mandatory = $true)]
        [string]$Setting
    )

    $raw = powercfg /QH SCHEME_CURRENT $Subgroup $Setting | Out-String

    if ($raw -notmatch "Current AC Power Setting Index:\s+0x([0-9a-fA-F]+)") {
        throw "Could not read AC value for $Subgroup/$Setting."
    }
    $ac = [Convert]::ToInt32($Matches[1], 16)

    if ($raw -notmatch "Current DC Power Setting Index:\s+0x([0-9a-fA-F]+)") {
        throw "Could not read DC value for $Subgroup/$Setting."
    }
    $dc = [Convert]::ToInt32($Matches[1], 16)

    return [ordered]@{
        ac = $ac
        dc = $dc
    }
}

function Get-PowerSnapshot {
    return [ordered]@{
        captured_at = (Get-Date).ToString("o")
        scheme_guid = Get-ActiveSchemeGuid
        display = Get-SettingIndices -Subgroup "SUB_VIDEO" -Setting "VIDEOIDLE"
        sleep = Get-SettingIndices -Subgroup "SUB_SLEEP" -Setting "STANDBYIDLE"
        hibernate = Get-SettingIndices -Subgroup "SUB_SLEEP" -Setting "HIBERNATEIDLE"
        lid = Get-SettingIndices -Subgroup "SUB_BUTTONS" -Setting "LIDACTION"
    }
}

function Save-Snapshot {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Path,

        [Parameter(Mandatory = $true)]
        [hashtable]$Snapshot
    )

    $Snapshot | ConvertTo-Json -Depth 6 | Set-Content -Encoding UTF8 -Path $Path
}

$before = Get-PowerSnapshot
Save-Snapshot -Path $snapshotPath -Snapshot $before

if ($RefreshBackup -or -not (Test-Path $backupPath)) {
    Save-Snapshot -Path $backupPath -Snapshot $before
}

$acDisplaySeconds = $AcDisplayMinutes * 60
$dcDisplaySeconds = $DcDisplayMinutes * 60

powercfg /SETACVALUEINDEX SCHEME_CURRENT SUB_VIDEO VIDEOIDLE $acDisplaySeconds
powercfg /SETACVALUEINDEX SCHEME_CURRENT SUB_SLEEP STANDBYIDLE 0
powercfg /SETACVALUEINDEX SCHEME_CURRENT SUB_SLEEP HIBERNATEIDLE 0
powercfg /SETACVALUEINDEX SCHEME_CURRENT SUB_BUTTONS LIDACTION 0

if ($IncludeBattery) {
    powercfg /SETDCVALUEINDEX SCHEME_CURRENT SUB_VIDEO VIDEOIDLE $dcDisplaySeconds
    powercfg /SETDCVALUEINDEX SCHEME_CURRENT SUB_SLEEP STANDBYIDLE 0
    powercfg /SETDCVALUEINDEX SCHEME_CURRENT SUB_SLEEP HIBERNATEIDLE 0
    powercfg /SETDCVALUEINDEX SCHEME_CURRENT SUB_BUTTONS LIDACTION 0
}

powercfg /S $before.scheme_guid

$after = Get-PowerSnapshot
Save-Snapshot -Path $snapshotPath -Snapshot $after

[ordered]@{
    mode = "headless_trading"
    backup_path = $backupPath
    current_snapshot_path = $snapshotPath
    include_battery = [bool]$IncludeBattery
    ac_display_minutes = $AcDisplayMinutes
    dc_display_minutes = $DcDisplayMinutes
    before = $before
    after = $after
} | ConvertTo-Json -Depth 6
