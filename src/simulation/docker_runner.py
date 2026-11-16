import subprocess
from pathlib import Path
from simulation.job_manager import job_paths, PROJECT_ROOT

# Name of the Docker image we will build.
TEST_IMAGE = "aerof-test:dev"

def run_docker_test(job_id="job_001"):
  """
  Run the Docker test using a job's input and output folders
  
  """
   job, input_dir, output_dir = job_paths(job_id)
    if not (input_dir / "points.csv").is_file():
        raise FileNotFoundError(f"Missing {input_dir / 'points.csv'}")
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        "docker", "run", "--rm",
        "--mount", f"type=bind,source={input_dir.resolve()},target=/work/input,readonly",
        "--mount", f"type=bind,source={output_dir.resolve()},target=/work/output",
        TEST_IMAGE
    ]
    return subprocess.run(command, cwd=PROJECT_ROOT, text=True,
                          capture_output=True, timeout=600)

def read_report(job_id):
    """Read the Docker test report if it exists."""
    _, _, output_dir = job_paths(job_id)
    report = output_dir / "docker_test_results.txt"
    return report.read_text(encoding="utf-8") if report.exists() else ""
  
