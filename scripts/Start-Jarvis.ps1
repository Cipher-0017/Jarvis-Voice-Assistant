# Start the OpenJarvis backend, wait until it is healthy, then open the desktop app.
# Intended to run at login from the Startup folder.

$ErrorActionPreference = 'SilentlyContinue'
$ProgressPreference = 'SilentlyContinue'

$OpenJarvisHome = if ($env:OPENJARVIS_ROOT) { $env:OPENJARVIS_ROOT } else { Join-Path $env:LOCALAPPDATA 'OpenJarvis' }
$JarvisCmd = Join-Path $OpenJarvisHome 'bin\jarvis.cmd'
$AppExe    = Join-Path $OpenJarvisHome 'openjarvis-desktop.exe'
$HealthUrl = 'http://127.0.0.1:8000/health'
$OllamaUrl = 'http://127.0.0.1:11434/api/tags'
$OllamaExe = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama app.exe'

function Test-Ollama {
    try {
        $resp = Invoke-WebRequest -UseBasicParsing -Uri $OllamaUrl -TimeoutSec 3
        return ($resp.StatusCode -eq 200)
    } catch {
        return $false
    }
}

# Give Ollama's own login startup a moment, then launch it ourselves if it is
# not running. Without Ollama the server falls back to a cloud model.
$ollamaDeadline = (Get-Date).AddSeconds(30)
while ((Get-Date) -lt $ollamaDeadline -and -not (Test-Ollama)) {
    Start-Sleep -Seconds 2
}
if (-not (Test-Ollama) -and (Test-Path $OllamaExe)) {
    Start-Process -FilePath $OllamaExe
    $ollamaDeadline = (Get-Date).AddSeconds(180)
    while ((Get-Date) -lt $ollamaDeadline -and -not (Test-Ollama)) {
        Start-Sleep -Seconds 2
    }
}

# Clear a stale PID file before starting. Windows reuses PIDs, so a leftover
# server.pid can point at an unrelated process (for example NVIDIA nvcontainer).
# ``jarvis start`` would then refuse and ``jarvis stop`` would kill the wrong
# process. Only drop the state when /health is down and the recorded PID is not
# a python/jarvis process, so a slow but real cold start is left alone.
function Test-Health {
    try {
        $resp = Invoke-WebRequest -UseBasicParsing -Uri $HealthUrl -TimeoutSec 3
        return ($resp.StatusCode -eq 200)
    } catch {
        return $false
    }
}

$StateDir  = if ($env:OPENJARVIS_HOME) { $env:OPENJARVIS_HOME } else { Join-Path $env:USERPROFILE '.openjarvis' }
$PidFile   = Join-Path $StateDir 'server.pid'
$StateFile = Join-Path $StateDir 'server.json'

if (-not (Test-Health)) {
    $recorded = @()
    if (Test-Path $PidFile) {
        $raw = (Get-Content $PidFile -Raw).Trim()
        if ($raw -match '^\d+$') { $recorded += [int]$raw }
    }
    if (Test-Path $StateFile) {
        try {
            $state = Get-Content $StateFile -Raw | ConvertFrom-Json
            if ($state.pid) { $recorded += [int]$state.pid }
        } catch {}
    }

    $stale = $false
    foreach ($procId in ($recorded | Select-Object -Unique)) {
        $proc = Get-Process -Id $procId -ErrorAction SilentlyContinue
        if (-not $proc) { $stale = $true; break }
        if ($proc.ProcessName -notin @('python', 'pythonw', 'jarvis')) { $stale = $true; break }
    }

    if ($stale) {
        Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
        Remove-Item $StateFile -Force -ErrorAction SilentlyContinue
        Remove-Item (Join-Path $StateDir 'server.identity.json') -Force -ErrorAction SilentlyContinue
    }
}

# Start the detached backend. If it is already running, this is harmless.
& $JarvisCmd start | Out-Null

# Wait for the API to answer. A cold start can take a while while the model loads.
$deadline = (Get-Date).AddSeconds(180)
$healthy = $false
while ((Get-Date) -lt $deadline) {
    try {
        $resp = Invoke-WebRequest -UseBasicParsing -Uri $HealthUrl -TimeoutSec 5
        if ($resp.StatusCode -eq 200) {
            $healthy = $true
            break
        }
    } catch {
        # Server is still starting.
    }
    Start-Sleep -Seconds 2
}

# Open the desktop app. It attaches to the already-running backend.
if (Test-Path $AppExe) {
    Start-Process -FilePath $AppExe
}
