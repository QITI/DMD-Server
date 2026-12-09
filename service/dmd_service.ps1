# Manage the DMD NDSP server as a Windows scheduled task that starts at boot
# (runs as SYSTEM, no login needed) and restarts the server if it exits.
#
# Run from an elevated (Administrator) PowerShell:
#   powershell -ExecutionPolicy Bypass -File service\dmd_service.ps1 <command>
#
# Commands:
#   install    create the task (enabled; starts at next boot)
#   start      start it now
#   stop       stop it now (also stops the running server)
#   disable    pause: stop it and do not start at boot
#   enable     resume: start at boot again (use "start" to start right away)
#   status     show task state and the running server process
#   uninstall  stop and delete the task
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("install", "uninstall", "start", "stop", "enable", "disable", "status")]
    [string]$Command,
    [int]$Port = 12345,
    [string]$Bind = "0.0.0.0"
)

$ErrorActionPreference = "Stop"
$TaskName = "DMD NDSP Server"
$runner = Join-Path $PSScriptRoot "run_dmd_server.ps1"

function Stop-Server {
    if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
        Stop-ScheduledTask -TaskName $TaskName
    }
    # Task Scheduler stops the PowerShell runner; make sure the server child goes too.
    Get-CimInstance Win32_Process -Filter "Name='powershell.exe' OR Name='python.exe'" |
        Where-Object { $_.CommandLine -like "*run_dmd_server.ps1*" -or $_.CommandLine -like "*dmd_server.py*" } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
}

switch ($Command) {
    "install" {
        $action = New-ScheduledTaskAction -Execute "powershell.exe" `
            -Argument "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$runner`" -Port $Port -Bind $Bind" `
            -WorkingDirectory (Split-Path -Parent $PSScriptRoot)
        $trigger = New-ScheduledTaskTrigger -AtStartup
        $trigger.Delay = "PT30S"   # give USB devices time to enumerate after boot
        $principal = New-ScheduledTaskPrincipal -UserId "SYSTEM" -LogonType ServiceAccount -RunLevel Highest
        $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) `
            -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
            -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -MultipleInstances IgnoreNew
        Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Principal $principal `
            -Settings $settings -Description "ARTIQ NDSP server for the Vialux DMD (DMD-Server/dmd_server.py), port $Port." `
            -Force | Out-Null
        Write-Output "Installed '$TaskName' (starts at boot). Run 'start' to start it now."
    }
    "uninstall" { Stop-Server; Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false; Write-Output "Removed '$TaskName'." }
    "start"     { Start-ScheduledTask -TaskName $TaskName; Write-Output "Started '$TaskName'." }
    "stop"      { Stop-Server; Write-Output "Stopped '$TaskName'." }
    "disable"   { Stop-Server; Disable-ScheduledTask -TaskName $TaskName | Out-Null; Write-Output "Paused '$TaskName' (stopped, will not start at boot)." }
    "enable"    { Enable-ScheduledTask -TaskName $TaskName | Out-Null; Write-Output "Enabled '$TaskName' (starts at boot)." }
    "status" {
        $t = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
        if (-not $t) { Write-Output "'$TaskName' is not installed."; break }
        $i = Get-ScheduledTaskInfo -TaskName $TaskName
        Write-Output "Task:        $TaskName"
        Write-Output "State:       $($t.State)"
        Write-Output "Last run:    $($i.LastRunTime)  (result $($i.LastTaskResult))"
        $p = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like "*dmd_server.py*" }
        Write-Output ("Server:      " + $(if ($p) { "running (PID $($p.ProcessId -join ', '))" } else { "not running" }))
    }
}
