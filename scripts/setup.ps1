# setup.ps1 -- one-time setup on Windows (Linux or macOS: scripts/setup.sh).
#   1. Python: creates .venv in the repository and installs requirements.txt (Python 3.12 or newer).
#   2. AERO-F: downloads the prebuilt solver image (needs Docker Desktop, running).
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1            # both
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Python    # only the Python environment
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Docker    # only the AERO-F image
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Build     # compile the image here (10-40 min)
#
# Environment: $env:AEROF_IMAGE picks another image.
param([switch]$Python, [switch]$Docker, [switch]$Build)
# Errors are checked explicitly: with ErrorActionPreference = 'Stop', Windows PowerShell 5.1 treats any text a program
# writes to stderr (pip and docker progress messages) as a fatal error.
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Image = if ($env:AEROF_IMAGE) { $env:AEROF_IMAGE } else { 'ghcr.io/nikklao/2d-flow-simulation/aero-f:latest' }
Set-Location $Root
if (-not ($Python -or $Docker -or $Build)) { $Python = $true; $Docker = $true }

function Invoke-Checked {
    # Run a program and stop if it fails (PowerShell does not stop on a program's exit code by itself).
    & $args[0] $args[1..($args.Count - 1)]
    if ($LASTEXITCODE -ne 0) { throw "failed (exit $LASTEXITCODE): $($args -join ' ')" }
}

if ($Python) {
    # The Python launcher (py) picks the newest installed Python 3.12+.
    if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
        throw 'The Python launcher (py) was not found; install Python 3.12 or newer from python.org (it includes py).'
    }
    $py = $null
    foreach ($v in '-3.14', '-3.13', '-3.12') {
        & py $v -c 'import sys' 2>$null
        if ($LASTEXITCODE -eq 0) { $py = $v; break }
    }
    if (-not $py) { throw 'Python 3.12 or newer was not found (install it from python.org).' }
    Write-Host "== Python environment (.venv, Python $($py.TrimStart('-')))"
    Invoke-Checked py $py -m venv .venv
    Invoke-Checked .venv\Scripts\python.exe -m pip install --upgrade pip
    Invoke-Checked .venv\Scripts\python.exe -m pip install -r requirements.txt
    Write-Host 'Activate it with:  .venv\Scripts\Activate.ps1'
}

if ($Docker -or $Build) {
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
        throw 'Docker is not installed (install Docker Desktop: https://docs.docker.com/desktop/).'
    }
    docker info *> $null
    if ($LASTEXITCODE -ne 0) { throw 'Docker is installed but not running; start Docker Desktop and retry.' }
    if ($Build) {
        Write-Host "== Building $Image from docker\Dockerfile"
        Invoke-Checked docker build --platform linux/amd64 -t $Image docker
    } else {
        Write-Host "== Downloading $Image"
        docker pull --platform linux/amd64 $Image
        if ($LASTEXITCODE -ne 0) {
            Write-Host 'Download failed. If the repository is private, log in first:'
            Write-Host '  docker login ghcr.io   (user: your GitHub name; password: a token with read:packages)'
            Write-Host 'or compile the image here with:  scripts\setup.ps1 -Build'
            exit 1
        }
    }
    Invoke-Checked docker run --rm --platform linux/amd64 $Image bash -c 'source ~/frg/aero_env.sh && test -x "$AEROF"'
    Write-Host 'AERO-F is ready. Open a shell in it with:  scripts\aerof.ps1'
}
