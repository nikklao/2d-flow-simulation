from pathlib import Path


def read_docker_report(simulatiom/docker_runner):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    return path.read_text(encoding="utf-8")
