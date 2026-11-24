# aerof.ps1 -- run a command in the AERO-F container (Windows; Linux or macOS: scripts/aerof.sh).
# The repository is mounted at /work and the command starts in the folder you are in, so relative paths in decks
# (e.g. ../../data) work as long as they stay inside the repository.
#
#   powershell -ExecutionPolicy Bypass -File scripts\aerof.ps1                  # interactive shell in the container
#   powershell -ExecutionPolicy Bypass -File scripts\aerof.ps1 bash run.sh      # run a case's run script
#   $env:NP = 4; ...\aerof.ps1 bash run.sh      # NP, NPF, NPS and QOIS are passed into the container when set
#
# Environment: $env:AEROF_IMAGE (image name), $env:AEROF_SHM (shared memory for MPI, default 4g).
# Tip: keep the repository on a fast local disk; on Windows, folders shared into Linux containers are slower than
# the WSL file system, which matters for large result files.
$Image = if ($env:AEROF_IMAGE) { $env:AEROF_IMAGE } else { 'ghcr.io/nikklao/2d-flow-simulation/aero-f:latest' }
$Shm = if ($env:AEROF_SHM) { $env:AEROF_SHM } else { '4g' }
$Sep = [IO.Path]::DirectorySeparatorChar
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path.TrimEnd($Sep)
$Here = (Get-Location).Path.TrimEnd($Sep)

if (-not ($Here -eq $Root -or $Here.StartsWith("$Root$Sep", [StringComparison]::OrdinalIgnoreCase))) {
    Write-Error "Run this from inside the repository ($Root)."
    exit 1
}
$Rel = $Here.Substring($Root.Length) -replace '\\', '/'

$opts = @('--rm', '--platform', 'linux/amd64', "--shm-size=$Shm", '-v', "${Root}:/work", '-w', "/work$Rel")
if (-not [Console]::IsInputRedirected -and -not [Console]::IsOutputRedirected) { $opts += '-it' }
foreach ($v in 'NP', 'NPF', 'NPS', 'QOIS') {
    $value = [Environment]::GetEnvironmentVariable($v)
    if ($value) { $opts += @('-e', "$v=$value") }
}
# @(...) keeps this a list even with one word: PowerShell unwraps a one-element list into a plain string, and
# splatting a string (@command) would pass it character by character (docker would try to run "b").
$command = @(if ($args.Count -gt 0) { $args } else { 'bash' })
docker run @opts $Image @command
exit $LASTEXITCODE
