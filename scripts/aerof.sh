#!/usr/bin/env bash
# aerof.sh -- run a command in the AERO-F container (Linux or macOS; Windows: scripts\aerof.ps1).
# The repository is mounted at /work and the command starts in the folder you are in, so relative paths in decks
# (e.g. ../../data) work as long as they stay inside the repository.
#
#   scripts/aerof.sh                        # interactive shell; AERO-F is $AEROF, see ~/frg/aero_env.sh
#   scripts/aerof.sh bash run.sh            # run a case's run script from its folder
#   NP=4 scripts/aerof.sh bash run.sh       # environment variables listed in PASS below are passed through
#
# Environment: AEROF_IMAGE (image name), AEROF_SHM (shared memory for MPI, default 4g).
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
IMAGE=${AEROF_IMAGE:-ghcr.io/nikklao/2d-flow-simulation/aero-f:latest}
PASS=(NP NPF NPS QOIS)        # variables forwarded into the container when they are set

case "$PWD/" in
    "$ROOT"/*) REL=${PWD#"$ROOT"} ;;
    *) echo "Run this from inside the repository ($ROOT)." >&2; exit 1 ;;
esac

opts=(--rm --platform linux/amd64 --shm-size="${AEROF_SHM:-4g}" -v "$ROOT:/work" -w "/work$REL")
[ -t 0 ] && [ -t 1 ] && opts+=(-it)
for v in "${PASS[@]}"; do [ -n "${!v:-}" ] && opts+=(-e "$v=${!v}"); done
# Docker Engine on Linux keeps file ownership as is: run as your own user ID so files written into the repository are
# yours. (Docker Desktop translates ownership itself.)
if [ "$(uname -s)" = Linux ] && ! docker info --format '{{.OperatingSystem}}' 2>/dev/null | grep -q 'Docker Desktop'; then
    opts+=(--user "$(id -u):$(id -g)")
fi
exec docker run "${opts[@]}" "$IMAGE" "${@:-bash}"
