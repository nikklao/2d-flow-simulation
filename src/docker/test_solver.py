import csv
from pathlib import Path

#paths in Docker container
input_folder = Path()
output_folder =Path()

#add the edgepoints data here
points_file = input_folder / "points.csv"

# Check that the CSV file exists.
if not points_file.exists():
    raise FileNotFoundError("points.csv was not found in the input folder.")

# Read the boundary points.
points = []

with points_file.open("r", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        x = float(row["x"])
        y = float(row["y"])
        points.append((x, y))

print("Docker successfully read the boundary points.")
print("Number of points:", len(points))

# Create the output folder if it does not exist.
output_folder.mkdir(parents=True, exist_ok=True)

# Write a test report.
report_file = output_folder / "docker_test_results.txt"

with report_file.open("w") as file:
    file.write("Docker integration test successful.\n")
    file.write(f"Number of points: {len(points)}\n")

    if points:
        file.write(f"First point: {points[0]}\n")

print("Results saved to:", report_file)

