[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$LoopArgs
)

$ErrorActionPreference = "Stop"

Add-Type @"
using System.Runtime.InteropServices;

public static class PowerRequestNative
{
    [DllImport("kernel32.dll")]
    public static extern uint SetThreadExecutionState(uint esFlags);
}
"@

$ES_CONTINUOUS = [uint32]2147483648
$ES_SYSTEM_REQUIRED = [uint32]1

$keepAwakeFlags = [uint32]($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)
[PowerRequestNative]::SetThreadExecutionState($keepAwakeFlags) | Out-Null

$loopScript = Join-Path $PSScriptRoot "run_mt5_signal_loop.py"
$exitCode = 0

try {
    & python -u $loopScript @LoopArgs
    if ($LASTEXITCODE) {
        $exitCode = $LASTEXITCODE
    }
}
finally {
    [PowerRequestNative]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
}

exit $exitCode
