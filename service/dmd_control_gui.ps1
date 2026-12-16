# Small window to start / stop the DMD NDSP server (scheduled task managed by
# dmd_service.ps1). Asks for administrator rights itself, because the task runs
# as SYSTEM. Launched from the "DMD Server" desktop shortcut.
param([int]$Port = 12345)

$ErrorActionPreference = "Stop"
$service = Join-Path $PSScriptRoot "dmd_service.ps1"
$TaskName = "DMD NDSP Server"

# Relaunch elevated (UAC prompt) if needed.
$identity = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if (-not $identity.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Start-Process powershell.exe -Verb RunAs -WindowStyle Hidden -ArgumentList @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden",
        "-File", "`"$PSCommandPath`"", "-Port", $Port)
    exit
}

Add-Type -AssemblyName System.Windows.Forms, System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()

function Get-ServerState {
    $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    $proc = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -like "*dmd_server.py*" } | Select-Object -First 1
    $listening = [bool](Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
    [pscustomobject]@{
        Installed = [bool]$task
        TaskState = if ($task) { "$($task.State)" } else { "not installed" }
        ServerPid = if ($proc) { $proc.ProcessId } else { $null }
        Listening = $listening
    }
}

function Invoke-Service([string]$Command) {
    try {
        $out = & $service $Command -Port $Port 2>&1 | Out-String
        Write-Log $out.Trim()
    } catch {
        Write-Log "ERROR ($Command): $($_.Exception.Message)"
    }
}

# --- window -------------------------------------------------------------
$form = New-Object System.Windows.Forms.Form
$form.Text = "DMD Server"
$form.Size = New-Object System.Drawing.Size(420, 330)
$form.FormBorderStyle = "FixedDialog"
$form.MaximizeBox = $false
$form.StartPosition = "CenterScreen"
$form.Font = New-Object System.Drawing.Font("Segoe UI", 9)

$status = New-Object System.Windows.Forms.Label
$status.Location = New-Object System.Drawing.Point(15, 12)
$status.Size = New-Object System.Drawing.Size(380, 28)
$status.Font = New-Object System.Drawing.Font("Segoe UI", 12, [System.Drawing.FontStyle]::Bold)
$form.Controls.Add($status)

$detail = New-Object System.Windows.Forms.Label
$detail.Location = New-Object System.Drawing.Point(15, 42)
$detail.Size = New-Object System.Drawing.Size(380, 20)
$detail.ForeColor = [System.Drawing.Color]::DimGray
$form.Controls.Add($detail)

function New-Button([string]$Text, [int]$X) {
    $b = New-Object System.Windows.Forms.Button
    $b.Text = $Text
    $b.Location = New-Object System.Drawing.Point($X, 70)
    $b.Size = New-Object System.Drawing.Size(120, 36)
    $form.Controls.Add($b)
    $b
}
$startBtn = New-Button "Start" 15
$stopBtn = New-Button "Stop" 145
$refreshBtn = New-Button "Refresh" 275

$bootBox = New-Object System.Windows.Forms.CheckBox
$bootBox.Text = "Start automatically at boot"
$bootBox.Location = New-Object System.Drawing.Point(15, 114)
$bootBox.Size = New-Object System.Drawing.Size(380, 22)
$form.Controls.Add($bootBox)

$log = New-Object System.Windows.Forms.TextBox
$log.Multiline = $true
$log.ReadOnly = $true
$log.ScrollBars = "Vertical"
$log.Location = New-Object System.Drawing.Point(15, 142)
$log.Size = New-Object System.Drawing.Size(375, 135)
$log.Font = New-Object System.Drawing.Font("Consolas", 8.5)
$form.Controls.Add($log)

function Write-Log([string]$Text) {
    if ($Text) { $log.AppendText("[$(Get-Date -Format HH:mm:ss)] $Text`r`n") }
}

$script:updatingBox = $false
function Update-View {
    $s = Get-ServerState
    if ($s.ServerPid -and $s.Listening) {
        $status.Text = "RUNNING"; $status.ForeColor = [System.Drawing.Color]::ForestGreen
    } elseif ($s.ServerPid) {
        $status.Text = "STARTING..."; $status.ForeColor = [System.Drawing.Color]::DarkOrange
    } else {
        $status.Text = "STOPPED  (DMD free)"; $status.ForeColor = [System.Drawing.Color]::Firebrick
    }
    $pidText = if ($s.ServerPid) { $s.ServerPid } else { "-" }
    $detail.Text = "Task: $($s.TaskState)   |   PID: $pidText   |   Port $Port listening: $($s.Listening)"
    $startBtn.Enabled = -not $s.ServerPid
    $stopBtn.Enabled = [bool]$s.ServerPid -or $s.TaskState -eq "Running"
    $script:updatingBox = $true
    $bootBox.Enabled = $s.Installed
    $bootBox.Checked = $s.Installed -and $s.TaskState -ne "Disabled"
    $script:updatingBox = $false
}

$startBtn.Add_Click({
    $form.UseWaitCursor = $true
    $s = Get-ServerState
    if (-not $s.Installed) { Write-Log "Task not installed; installing."; Invoke-Service "install" }
    elseif ($s.TaskState -eq "Disabled") { Invoke-Service "enable" }
    Invoke-Service "start"
    $form.UseWaitCursor = $false
    Update-View
})
$stopBtn.Add_Click({
    $form.UseWaitCursor = $true
    Invoke-Service "stop"
    $form.UseWaitCursor = $false
    Update-View
})
$refreshBtn.Add_Click({ Update-View })
$bootBox.Add_CheckedChanged({
    if ($script:updatingBox) { return }
    if ($bootBox.Checked) {
        Enable-ScheduledTask -TaskName $TaskName | Out-Null; Write-Log "Will start at boot."
    } else {
        Disable-ScheduledTask -TaskName $TaskName | Out-Null; Write-Log "Will NOT start at boot."
    }
    Update-View
})

# Poll so the status follows the server as it starts up / exits.
$timer = New-Object System.Windows.Forms.Timer
$timer.Interval = 2000
$timer.Add_Tick({ Update-View })
$timer.Start()

Update-View
Write-Log "Log file: $(Join-Path (Split-Path -Parent $PSScriptRoot) 'logs\service_console.log')"
[void]$form.ShowDialog()
$timer.Stop()
