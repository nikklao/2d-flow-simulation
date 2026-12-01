# Airfoil edge points

Open a filled silhouette, preview evenly spaced points along its outline, export
coordinates and images, and generate a mesh for a 2D flow simulation with AERO-F. 
Its Aerodynamics tab can plot pressure samples and estimate pressure forces from a CSV.
The flow solver is not compiled here: it is provided as a container image that GitHub
builds from `docker/Dockerfile` (see [Flow solver (AERO-F)](#flow-solver-aero-f)).

## Setup

The setup scripts create the Python environment and download the AERO-F image in one
step (Docker Desktop must be installed and running):

```bash
scripts/setup.sh                                               # Linux or macOS
```

```bash
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1     # Windows
```

Each takes options to do only one part (`--python`/`-Python`, `--docker`/`-Docker`).
To set up the Python environment by hand instead, use Python 3.12 or newer. From this
repository's root folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, use `py -3.12 -m venv .venv`, then activate with
`.venv\Scripts\activate` instead. In VS Code, select the `.venv` interpreter.


## Using the GUI

```bash
python app/main.py
```

1. Click **Open image…** and choose a filled silhouette. Sample images are in
   `data/examples/`.
2. Set **Points per outline** with the slider. The preview updates as you change it.
3. Set **Trailing edge** to the direction of the airfoil's trailing tip. The blue point
   marks this tip and is point 0; the other boundary points are red.
4. If needed, use **Flip horizontally** to mirror the image. This changes the image and
   point coordinates used for export and meshing.
5. Click **Save results…**, choose an output folder, and confirm replacement if that
   folder already contains result files. Exports include `points.csv`, `summary.json`,
   `annotated.png`, and `mask.png`.
6. Click **Mesh** to mesh the largest detected outline. If results have not been saved
   yet, the app first asks for an output folder and saves the point results there. The
   mesh is written as `mesh.top` in that same folder and a mesh preview appears in the
   **Mesh** tab. The **Points** tab returns to the outline preview.

The preview may be resized without changing exported coordinates; coordinates use the
original image's pixel grid.

### Aerodynamics tab

The tab loads a CSV of **already extracted** surface pressure samples. It does not run
the solver or parse AERO-F result files.  Required columns are `x`, `y`, and `pressure`;
an angle column is optional for a single case. For multiple cases, use
`angle_of_attack_deg` (also accepted: `angle_of_attack`, `alpha`, or `aoa`). Each angle's
rows must list one closed body contour in boundary order; do not repeat the first point
at the end. Use mesh coordinates in metres (x right, y up) and gauge pressure in pascals.

The tab calculates pressure forces and plots them against angle of attack

## Command-line use

Extract points from an image and save results to `output`:

```bash
python app/main.py data/examples/airfoils/cambered.png --count 100 --output output
```

To generate a mesh as well, specify a `.top` file with `--mesh`:

```bash
python app/main.py data/examples/airfoils/cambered.png --count 100 --output output --mesh output/mesh.top
```

Add `--view-mesh` to open the generated mesh in Gmsh. Mesh generation can also be run
without opening a viewer:

```bash
python app/main.py path/to/airfoil.png --count 100 --output output --mesh output/mesh.top
```

Use `--spacing 10` instead of `--count 100` to choose approximate pixel spacing.
Other extraction options include `--trailing-edge left`, `--foreground dark` (or
`light`), `--threshold 150`, `--min-area 100`, and `--include-holes`. Run the launcher
with `--help` to see all command-line options.

Exports are `points.csv`, `summary.json`, `annotated.png`, and `mask.png`.
CSV columns are `outline_id,point_id,x,y`. Point 0 is the selected trailing edge.
Coordinates use original image pixels: origin at top left, x right, y down.
The closing point is not repeated. Command-line runs replace files in the chosen
output folder. The `.top` mesh is built from the largest outline and represents a
one-layer tetrahedral mesh around the body; it is intended for the project's AERO-F
workflow, not as a substitute for running a CFD solver.

## Use from Python

Run your calling script from the repository root:

```python
from processing.edge_points import main

result = main("airfoil.png", count=100, output=None)
points = result["boundaries"][0]["points"]
```

The largest outline comes first. Each boundary contains a NumPy `points` array,
`perimeter`, and `area`. Set `output=None` to skip saving files. Importing the
processing module does not open the GUI.

## Tests

```bash
python -m pytest tests -q
```

Tests cover sampling, image loading, exports, input validation, offscreen GUI
rendering, and clean symmetric/cambered airfoil geometry. To regenerate airfoil
examples and their results:

```bash
python -m tests.test_airfoils --save-examples
```

## Flow solver (AERO-F)

AERO-F (Farhat Research Group, Stanford; public domain) and its tools run in a Linux
container, so the same build works on Windows, macOS and Linux. On every push to `main`
that changes `docker/`, GitHub Actions (`.github/workflows/aero-f-image.yml`) compiles
the image and publishes it as `ghcr.io/nikklao/2d-flow-simulation/aero-f`. The setup
scripts download it; nobody has to compile AERO-F locally.

Open a shell in the container from anywhere inside the repository:

```bash
scripts/aerof.sh                                               # Linux or macOS
```
```bash
powershell -ExecutionPolicy Bypass -File scripts\aerof.ps1     # Windows
```

The repository is mounted at `/work`, and the shell starts in the folder you ran the
script from. A command can be given directly, e.g. `scripts/aerof.sh bash run.sh`.
Inside, `source ~/frg/aero_env.sh` (done automatically in interactive shells) defines
`$AEROF` (the solver), `$SOWER`, `$PARTNMESH`, `$XP2EXO`, `$GMSH2TOP` and `$CD2TET`;
run the solver with `mpirun -np 4 "$AEROF" FluidFile`. Use at most as many MPI ranks as
the computer has CPU cores, and give Docker Desktop enough memory (Settings > Resources).

Notes:

- The image contains only the compiled programs (no Python); run the meshing code on
  the host as above, then AERO-F in the container.
- Results depend on the build in the last digits (compiler flags, CPU), and unsteady
  flows can amplify that. Everyone should use the published image for comparable runs.
- `docker/Dockerfile` pins the AERO-F commit (`AEROF_REF`). To update the solver, change
  that line and push; the workflow publishes the new image. Each image is also tagged
  with the commit it was built from (`:sha-<commit>`), so older versions stay available.
- If the repository is private, collaborators need `docker login ghcr.io` with a GitHub
  token that has `read:packages`.
- To compile the image yourself instead: `scripts/setup.sh --build` (10 to 40 minutes;
  give Docker at least 8 GB of memory).

## Folder layout

- `app/`: launcher and command-line options.
- `gui/`: desktop interface, previews, and aerodynamic plots.
- `processing/`: image processing, sampling, meshing, exports, and pressure-force analysis.
- `data/examples/`: sample silhouettes
- `tests/`: pytest tests.
- `docker/`: AERO-F container recipe (`Dockerfile`) and its environment script.
- `scripts/`: setup and container launch scripts for Linux/macOS (`.sh`) and Windows (`.ps1`).
- `.github/workflows/`: the cloud build of the AERO-F image.
- 
## Input limits

Use clear filled shapes on plain contrasting backgrounds. Photos, shadows,
textures, thick outlines, and clipped shapes may need preprocessing. Images must
be 8-bit; transparent images are composited on white. The trailing edge is
estimated from the selected extreme of the pixel outline, not a subpixel
aerodynamic calculation. Pixel coordinates are not physical dimensions.
