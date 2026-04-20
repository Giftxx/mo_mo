[CmdletBinding()]
param(
    [string]$BackupPath
)

$ErrorActionPreference = "Stop"

if (-not $BackupPath) {
    $repoRoot = Split-Path -Parent $PSScriptRoot
    $BackupPath = Join-Path $repoRoot "artifacts\\power_profile_backup.json"
}

if (-not (Test-Path $BackupPath)) {
    throw "Backup file not found: $BackupPath"
}

$backup = Get-Content -Raw -Path $BackupPath | ConvertFrom-Json

function Restore-Setting {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Subgroup,

        [Parameter(Mandatory = $true)]
        [string]$Setting,

        [Parameter(Mandatory = $true)]
        [int]$AcValue,

        [Parameter(Mandatory = $true)]
        [int]$DcValue
    )

    powercfg /SETACVALUEINDEX SCHEME_CURRENT $Subgroup $Setting $AcValue
    powercfg /SETDCVALUEINDEX SCHEME_CURRENT $Subgroup $Setting $DcValue
}

Restore-Setting -Subgroup "SUB_VIDEO" -Setting "VIDEOIDLE" -AcValue ([int]$backup.display.ac) -DcValue ([int]$backup.display.dc)
Restore-Setting -Subgroup "SUB_SLEEP" -Setting "STANDBYIDLE" -AcValue ([int]$backup.sleep.ac) -DcValue ([int]$backup.sleep.dc)
Restore-Setting -Subgroup "SUB_SLEEP" -Setting "HIBERNATEIDLE" -AcValue ([int]$backup.hibernate.ac) -DcValue ([int]$backup.hibernate.dc)
Restore-Setting -Subgroup "SUB_BUTTONS" -Setting "LIDACTION" -AcValue ([int]$backup.lid.ac) -DcValue ([int]$backup.lid.dc)

powercfg /S $backup.scheme_guid

[ordered]@{
    restored_from = $BackupPath
    scheme_guid = $backup.scheme_guid
    restored_at = (Get-Date).ToString("o")
    display = $backup.display
    sleep = $backup.sleep
    hibernate = $backup.hibernate
    lid = $backup.lid
} | ConvertTo-Json -Depth 5
