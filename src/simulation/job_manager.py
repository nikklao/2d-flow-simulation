"""Create and manage per-simulation working directories."""
from pathlib import Path
import shutil
import re

PROJECT_ROOT = Path(__file__).resolve().parents[1]
JOBS_ROOT = PROJECT_ROOT / "data" / "jobs"

def prepare_job(csv_path, job_id):
    """Copy a points CSV into a safe job folder and create output folders."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", job_id):
        raise ValueError("Job name may contain letters, numbers, underscores, and hyphens only.")
    source = Path(csv_path).expanduser().resolve()
    if not source.is_file() or source.name.lower() != "points.csv":
        raise FileNotFoundError("Choose an existing file named points.csv.")
    job = JOBS_ROOT / job_id
    input_dir, output_dir = job / "input", job / "output"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, input_dir / "points.csv")
    return job


def job_paths(job_id):
    """Return the input and output directories for a prepared job."""
    job = JOBS_ROOT / job_id
    return job, job / "input", job / "output"
