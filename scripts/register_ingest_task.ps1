# One-time setup: registers the Windows Scheduled Task that runs
# scripts\run_ingest_local.ps1 daily. Re-run this script any time to update the
# task's settings (Register-ScheduledTask -Force overwrites the existing one).
#
# Requirements this satisfies (SAIF1 advisor ruling):
#   - Does not require the machine to be awake at a fixed instant: StartWhenAvailable
#     makes a missed trigger fire on next logon/wake instead of being skipped.
#   - Runs only when the user is logged on (not "whether logged on or not"):
#     this keeps it using the same Windows Credential Manager-backed git
#     credentials already configured for this repo, without storing a
#     Windows account password for the task - the simpler, more reliable
#     choice for a developer's own always-logged-in machine.
#
#     KNOWN PROPERTY, NOT A BUG: because of this, ingestion only runs while
#     the user is logged in. If they do not log in for a week, NOTHING runs
#     that week - StartWhenAvailable fires it on next logon and state-based
#     due-ness (provenance.ingestion_pass) makes that catch-up safe, but the
#     data stays stale until then. That is the accepted trade against storing
#     a Windows password for the task, and it is why data/results/_ingest_
#     status.json's timestamp matters: a week-old timestamp means exactly
#     this - the laptop wasn't logged into, not that something is broken.
#   - Never prompts or blocks: run_ingest_local.ps1 is run hidden
#     ($ErrorActionPreference = "Continue" inside it, no read-host anywhere).
#   - No new credentials of any kind - it reuses the git push access this
#     repo already has.

$taskName = "SAIF1 ingest"
$repoRoot = Split-Path -Parent $PSScriptRoot
$wrapper = Join-Path $repoRoot "scripts\run_ingest_local.ps1"

$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$wrapper`"" `
    -WorkingDirectory $repoRoot

# Daily at 09:00 local time. Sessions are ingested on a multi-day timescale
# (first pass >24h after a session, second pass >=7 days later), so a fixed
# daily trigger is frequent enough; StartWhenAvailable below is what actually
# matters for reliability, not the exact hour.
$trigger = New-ScheduledTaskTrigger -Daily -At "09:00"

$settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -DontStopOnIdleEnd `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 2) `
    -MultipleInstances IgnoreNew

$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Force |
    Out-Null

Write-Host "Registered scheduled task '$taskName'."
Get-ScheduledTask -TaskName $taskName | Format-List TaskName, State
Get-ScheduledTaskInfo -TaskName $taskName | Format-List LastRunTime, NextRunTime, LastTaskResult
