# Local scheduled-run wrapper for scripts/ingest_due_sessions.py.
#
# WHY THIS EXISTS, NOT A GITHUB ACTIONS SCHEDULE: livetiming.formula1.com
# returns a CloudFront 403 "Request blocked" for GitHub Actions' outbound
# (Azure) IP ranges - confirmed with three User-Agents (curl default, a
# browser UA, and FastF1's own "BestHTTP") from two different Azure IPs, all
# 403. TCP connect and TLS both succeeded (0.266s), so this is a WAF decision
# on the source IP range, not a broken network path or a header problem. The
# mirror (livetiming-mirror.fastf1.dev) answers but 404s on the real resource
# path, so it does not serve as a working fallback here. See
# .github/workflows/ingest.yml for the fuller record of this finding - that
# workflow is kept, schedule disabled, specifically so nobody re-attempts
# CI-hosted ingestion from scratch without reading why it doesn't work.
#
# This wrapper is invoked by a Windows Scheduled Task ("SAIF1 ingest", created
# by scripts/register_ingest_task.ps1). It must NEVER prompt or block on
# input - it runs unattended, possibly with no one watching.
#
# FAILURE VISIBILITY: there is no CI dashboard for a local run. The ingestion
# script itself writes data/results/_ingest_status.json on every invocation -
# success, failure, or rate-limited - and this wrapper ALWAYS checks it in
# regardless of the ingestion script's exit code (the commit below is gated
# only on "did anything under data/results actually change", never on
# success/failure) - a failed run's status must reach the repo just as
# reliably as a successful run's, or a stale timestamp becomes ambiguous
# between "investigate this" and "the laptop was simply off". That status
# file, not this wrapper's own exit code, is the record: staleness is visible
# directly in its timestamp with no alerting needed, and it survives the
# machine never waking up at all (which a CI red-run signal cannot detect
# either).
#
# KNOWN PROPERTY: the scheduled task that invokes this runs only while the
# user is logged in (LogonType Interactive - see register_ingest_task.ps1).
# A week with no login is a week with no ingestion; StartWhenAvailable and
# state-based due-ness make the eventual catch-up safe, but the status file's
# timestamp will simply be a week old until then. That is expected, not a
# failure to investigate.

$ErrorActionPreference = "Continue"

$repoRoot = Split-Path -Parent $PSScriptRoot

# ATTEMPT MARKER - the very first thing this script does, before anything that
# can throw or be killed (interpreter resolution, logging, git, Python).
# WHY: the status file (_ingest_status.json) is written by the Python script,
# so a run that dies before Python starts - or that powershell.exe itself is
# killed during - leaves it UNTOUCHED, and "last run" silently means "last
# SUCCESSFUL run": a string of dead runs looks exactly like a quiet period with
# nothing due. This marker records that an attempt STARTED, and how far it got
# (stage), so "started but never completed" is visible instead of invisible.
# It is local-only (gitignored - see .gitignore) and served by GET
# /ingest-status as `last_attempt`. Written without a BOM so json.loads can
# read it; every write is wrapped so the marker can never itself break the run.
$attemptFile = Join-Path $repoRoot "data\results\_ingest_attempt.json"
$script:startedAt = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ss") + "+00:00"
$script:previousIncomplete = $false
$script:previousStartedAt = $null
try {
    if (Test-Path $attemptFile) {
        $prev = Get-Content $attemptFile -Raw | ConvertFrom-Json
        if ($prev -and -not $prev.completed_at) {
            $script:previousIncomplete = $true
            $script:previousStartedAt = $prev.started_at
        }
    }
} catch { }

function Write-Attempt([string]$stage, $exitCode = $null, [bool]$completed = $false) {
    try {
        $doc = [ordered]@{
            started_at                  = $script:startedAt
            stage                       = $stage
            completed_at                = $null
            exit_code                   = $exitCode
            pid                         = $PID
            previous_attempt_incomplete = $script:previousIncomplete
            previous_attempt_started_at = $script:previousStartedAt
        }
        if ($completed) { $doc.completed_at = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ss") + "+00:00" }
        New-Item -ItemType Directory -Force -Path (Split-Path $attemptFile) | Out-Null
        [System.IO.File]::WriteAllText($attemptFile, ($doc | ConvertTo-Json), (New-Object System.Text.UTF8Encoding $false))
    } catch { }
}
Write-Attempt "started"

Set-Location $repoRoot

$logDir = Join-Path $repoRoot "data\ingest_logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
# Keep only the last 30 local run logs - these are a convenience for debugging
# a specific run, not the record of what happened (the committed status file
# and the git history of data/results/ are).
Get-ChildItem $logDir -Filter "ingest_*.log" -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending | Select-Object -Skip 30 | Remove-Item -ErrorAction SilentlyContinue

$logFile = Join-Path $logDir ("ingest_{0}.log" -f (Get-Date -Format "yyyyMMdd_HHmmss"))
$script = Join-Path $repoRoot "scripts\ingest_due_sessions.py"

# RESOLVE the interpreter rather than hardcoding one spelling of the venv
# folder - a hardcoded ".venv\Scripts\python.exe" is exactly what broke
# silently (exit 0xC0000135-class failure, no ingestion, five days unnoticed)
# when the venv here was renamed to "venv" on 24 Sep. Check both names; if
# neither exists, FAIL LOUDLY (write to the log AND stderr, non-zero exit)
# naming both paths checked, instead of letting `&` on a missing exe produce
# a cryptic native-command error under $ErrorActionPreference = "Continue".
$pythonCandidates = @(
    (Join-Path $repoRoot ".venv\Scripts\python.exe"),
    (Join-Path $repoRoot "venv\Scripts\python.exe")
)
# SAIF1_PYTHON overrides the search (a recovery on a rebuilt machine, or a test) - but only if it exists:
# a mistyped override must fail loudly below, never silently fall back to a different interpreter.
if ($env:SAIF1_PYTHON) { $pythonCandidates = @($env:SAIF1_PYTHON) }
$python = $pythonCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $python) {
    $msg = "[wrapper] FATAL: no Python interpreter found. Checked:`n  " + ($pythonCandidates -join "`n  ") +
           "`nCreate or rename the virtual environment to one of these paths, then re-run."
    Add-Content -Path $logFile -Value $msg
    Write-Attempt "failed_no_interpreter" 1 $true
    Write-Error $msg
    exit 1
}
Write-Attempt "interpreter_resolved"
Add-Content -Path $logFile -Value "[wrapper] using interpreter: $python"

& $python $script --log-level INFO *>&1 | Tee-Object -FilePath $logFile -Append | Out-Null
$ingestExit = $LASTEXITCODE
Write-Attempt "ingest_finished" $ingestExit
Add-Content -Path $logFile -Value "`n[wrapper] ingest_due_sessions.py exit code: $ingestExit"

# Commit and push only if something under data/results actually changed
# (the ingestion script's own no-noise-commit logic already avoids touching a
# file that didn't change; this second check is the repo-level guard that
# turns "nothing changed" into "no commit", same as the (disabled) GH workflow).
$changed = git status --porcelain -- data/results

# SUPPRESS AN IDENTICAL REPEAT OF A COMMITTED FAILURE. The status file's timestamp changes every run, so a run
# that fails the same way every day would otherwise add a commit a day to a public repository saying nothing
# new. If the ONLY thing that changed is that status file, and it differs from the committed copy by nothing
# but its timestamp, and the committed copy is itself a failure, skip the COMMIT. The file on disk stays
# updated (age and last_attempt in GET /ingest-status stay truthful) - only the commit is skipped. The first
# occurrence, a different error or session, a recovery to "ok", any other changed file, and any doubt at
# all (the helper fails open) all commit as before. Identical "ok" runs still commit: that timestamp is the
# repository's heartbeat. See scripts/ingest_status_repeat.py.
$suppress = $false
if ($changed) {
    $others = @($changed | Where-Object { $_ -notmatch '_ingest_status\.json\s*$' })
    if ($others.Count -eq 0) {
        $repeatOutput = & $python (Join-Path $repoRoot "scripts\ingest_status_repeat.py") $repoRoot 2>&1
        if ($LASTEXITCODE -eq 0) { $suppress = $true }
        Add-Content -Path $logFile -Value "[wrapper] status repeat check (exit $LASTEXITCODE): $repeatOutput"
    }
}

if ($changed -and $suppress) {
    Add-Content -Path $logFile -Value "[wrapper] only the status timestamp changed and it repeats a committed failure; file updated on disk, NOT committed."
} elseif ($changed) {
    git add data/results
    git -c user.name="saif1-ingest-local" -c user.email="ingest-local@localhost" `
        commit -m "ingest: local scheduled run $(Get-Date -Format o)" | Out-Null
    git push 2>&1 | Add-Content -Path $logFile
    Add-Content -Path $logFile -Value "[wrapper] committed and pushed: `n$changed"
} else {
    Add-Content -Path $logFile -Value "[wrapper] nothing changed under data/results; no commit."
}

Write-Attempt "completed" $ingestExit $true
exit $ingestExit
