#!/usr/bin/env bash
# setup.sh -- one-time setup on Linux or macOS (Windows: scripts\setup.ps1).
#   1. Python: creates .venv in the repository and installs requirements.txt (Python 3.12 or newer).
#   2. AERO-F: downloads the prebuilt solver image (needs Docker Desktop or Docker Engine, running).
#
#   scripts/setup.sh              # both
#   scripts/setup.sh --python     # only the Python environment
#   scripts/setup.sh --docker     # only the AERO-F image
#   scripts/setup.sh --build      # compile the AERO-F image here instead of downloading it (10-40 min)
#
# Environment: PYTHON=python3.13 picks the interpreter; AEROF_IMAGE=<name> picks another image.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
IMAGE=${AEROF_IMAGE:-ghcr.io/nikklao/2d-flow-simulation/aero-f:latest}
cd "$ROOT"

python_env() {
    local py=${PYTHON:-}
    if [ -z "$py" ]; then
        for candidate in python3.14 python3.13 python3.12 python3; do
            command -v "$candidate" >/dev/null && { py=$candidate; break; }
        done
    fi
    [ -n "$py" ] || { echo "No Python found; install Python 3.12 or newer." >&2; exit 1; }
    "$py" -c 'import sys; sys.exit(sys.version_info < (3, 12))' \
        || { echo "$py is $("$py" --version 2>&1); Python 3.12 or newer is needed (set PYTHON=...)." >&2; exit 1; }
    echo "== Python environment (.venv, $("$py" --version 2>&1))"
    "$py" -m venv .venv
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r requirements.txt
    echo "Activate it with:  source .venv/bin/activate"
}

aerof_image() {
    local mode=$1
    command -v docker >/dev/null || { echo "Docker is not installed (https://docs.docker.com/get-docker/)." >&2; exit 1; }
    docker info >/dev/null 2>&1 || { echo "Docker is installed but not running; start Docker Desktop and retry." >&2; exit 1; }
    # The image is built for x86-64. On Apple-silicon Macs Docker Desktop runs it through emulation (slower).
    if [ "$mode" = build ]; then
        echo "== Building $IMAGE from docker/Dockerfile"
        docker build --platform linux/amd64 -t "$IMAGE" docker
    else
        echo "== Downloading $IMAGE"
        if ! docker pull --platform linux/amd64 "$IMAGE"; then
            echo "Download failed. If the repository is private, log in first:" >&2
            echo "  docker login ghcr.io   (user: your GitHub name; password: a token with read:packages)" >&2
            echo "or compile the image here with:  scripts/setup.sh --build" >&2
            exit 1
        fi
    fi
    docker run --rm --platform linux/amd64 "$IMAGE" bash -c 'source ~/frg/aero_env.sh && test -x "$AEROF"' \
        && echo "AERO-F is ready. Open a shell in it with:  scripts/aerof.sh"
}

case "${1:-all}" in
    all)      python_env; aerof_image pull ;;
    --python) python_env ;;
    --docker) aerof_image pull ;;
    --build)  aerof_image build ;;
    *) sed -n '2,13p' "$0"; exit 1 ;;
esac
