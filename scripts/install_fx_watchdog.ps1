# Registers a Windows scheduled task that runs scripts/fx_watchdog.py at logon and
# every 5 minutes, so the bot comes back after a crash or reboot.
#
#   powershell -ExecutionPolicy Bypass -File scripts\install_fx_watchdog.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\install_fx_watchdog.ps1 -Remove
#
# It runs only while you are logged on (the MT5 terminal needs your desktop session).
param([switch]$Remove)

$ErrorActionPreference = 'Stop'
$name = 'FX trend bot watchdog'

if ($Remove) {
    Unregister-ScheduledTask -TaskName $name -Confirm:$false
    Write-Host "Removed task '$name'. A running bot is not affected."
    return
}

$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\pythonw.exe'
if (-not (Test-Path $python)) { throw "Not found: $python (create the virtual environment first)" }

$action = New-ScheduledTaskAction -Execute $python -Argument "`"$root\scripts\fx_watchdog.py`"" -WorkingDirectory $root
$user = "$env:USERDOMAIN\$env:USERNAME"
$triggers = @(
    (New-ScheduledTaskTrigger -AtLogOn -User $user),
    (New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 5))
)
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 4)
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $name -Action $action -Trigger $triggers -Settings $settings `
    -Principal $principal -Force | Out-Null
Write-Host "Installed task '$name'. Remove it with -Remove."
