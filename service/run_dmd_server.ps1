# Runs the DMD NDSP server and restarts it whenever it exits (e.g. DMD not
# connected yet at boot, USB unplugged, crash). Started by the scheduled task
# created with dmd_service.ps1; can also be run by hand for testing.
param(
    [int]$Port = 12345,
    [string]$Bind = "0.0.0.0",
    [int]$RestartDelaySeconds = 60
)

$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo ".venv\Scripts\python.exe"
$server = Join-Path $repo "dmd_server.py"
$logDir = Join-Path $repo "logs"
$consoleLog = Join-Path $logDir "service_console.log"

New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
Set-Location $repo

while ($true) {
    Add-Content -Path $consoleLog -Value "=== $(Get-Date -Format s) starting dmd_server.py (port $Port, bind $Bind) ==="
    # Merge stderr into stdout and append to the console log.
    & $python $server --port $Port --bind $Bind 2>&1 | ForEach-Object {
        if ($_ -is [System.Management.Automation.ErrorRecord]) { $_.Exception.Message } else { "$_" }
    } | Add-Content -Path $consoleLog
    Add-Content -Path $consoleLog -Value "=== $(Get-Date -Format s) dmd_server.py exited with code $LASTEXITCODE; restarting in $RestartDelaySeconds s ==="
    Start-Sleep -Seconds $RestartDelaySeconds
}
