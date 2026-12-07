# Airfoil edge points

Open a filled silhouette, preview evenly spaced points along its outline, export
coordinates and images, and generate a mesh for a 2D flow simulation with AERO-F. 
Its Aerodynamics window displays AERO-F field plots and lift/drag histories.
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

**Velocity (m/s)** sets the incoming flow speed, and **Angle of attack (°)** sets its angle
in the mesh plane. The defaults are 65.63 m/s and 5°. The selected values apply to each
new run, including an existing case. For pitching, they also apply to the starting steady
solution. Preset 1 changes the point count, simulation type, and CPU count; it keeps your
velocity and angle choices.

To save your own preset, choose the five settings above, open **Preset**, and click
**Save current settings…**. Enter a name. Saved presets include velocity and angle of
attack and remain available after restarting the app. Select one from the dropdown
and click **Apply preset** to restore it. Saving with the same name asks before replacing it.
Presets are stored in a small `2d-flow-sim/presets.json` file in your user application-data folder.

1. Click **Open image…** and choose a filled silhouette. Sample images are in
   `examples/`.
2. Set **Points per outline** with the slider. The preview updates as you change it.
3. The flow runs from left to right, so the trailing edge is the outline's rightmost point.
   The blue point marks it and is point 0; the other boundary points are red. If the
   trailing edge points left, check **Flip horizontally** to mirror the image. This changes
   the image and point coordinates used for export and meshing.
4. Click **Mesh** to mesh the largest detected outline. The point results and the mesh
   are saved in `data/image_name/` by default. Exports include `points.csv`, `summary.json`,
   `annotated.png`, and `mask.png`; the mesh is written as `<image name>.top` in the same
   folder. A mesh preview appears in the **Mesh** tab. The **Points** tab returns to the
   outline preview.
5. Click **Run simulation** to run AERO-F on the mesh in Docker (it meshes first if
   needed; Docker Desktop must be running). The menu next to it chooses the simulation:
   `steady` (fastest), `unsteady` or `pitching` (slowest; see
   [Running AERO-F on a mesh](#running-aero-f-on-a-mesh)). **CPUs** sets the number of MPI
   ranks, up to the number of CPUs Docker can use (by default all of them, up to 16); it
   reads `auto` until Docker answers. The run goes on in the background, shows its progress
   in the status bar, and writes the project to `aerof/` next to the mesh. While it runs,
   the button reads **Stop**. The solver's own output goes to the terminal the app was
   started from, and to `log.<simulation>.out` in the case folder.
6. To use a different folder, click **Save to…** and choose one; confirm replacement if
   it already contains result files. The current points are saved there right away, and
   later saves and meshes go to that folder for the rest of the session.

The preview may be resized without changing exported coordinates; coordinates use the
original image's pixel grid.

### Aerodynamics window

Click **Aerodynamics…** at the top of the app to open a separate, resizable results
window. It also opens automatically when a simulation finishes. You can maximize it
to give the plots more room; on smaller screens, scroll to see the full plot grid.
The main window stays usable while Aerodynamics is open.

Click **Load AERO-F .exo…** to view pressure, velocity magnitude, and Mach number.
Use the frame slider or **Play** to browse an unsteady run. The matching
`LiftandDrag.out` is loaded automatically when found; **Load lift/drag…** lets you
choose another force history to plot against time. Closing the window pauses playback
and keeps the loaded results and selected frame available when you reopen it.

## Command-line use

Extract points from an image and save results to `data/cambered/` (the default,
`data/image_name/`):

```bash
python app/main.py examples/cambered.png --count 100
```

Use `--output` to save them in another folder instead. To generate a mesh too,
specify a `.top` file with `--mesh`:

```bash
python app/main.py examples/cambered.png --count 100 --mesh data/cambered/cambered.top
```

Add `--view-mesh` to open the generated mesh in Gmsh (launches external app).

Use `--spacing 10` instead of `--count 100` to choose approximate pixel spacing.
Other extraction options include `--foreground dark` (or `light`), `--threshold 150`,
`--min-area 100`, and `--include-holes`. Run the launcher with `--help` to see all
command-line options.

Exports are `points.csv`, `summary.json`, `annotated.png`, and `mask.png`.
CSV columns are `outline_id,point_id,x,y`. Point 0 is the trailing edge, the outline's
rightmost point (the flow runs from left to right).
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

### Running AERO-F on a mesh

Add `--aerof` to a command-line run: the outline is meshed, AERO-F runs on the mesh in the
container (Docker must be running; the image is downloaded the first time), and the
results are merged into an Exodus file for ParaView:

```bash
python app/main.py examples/cow1.jpg --count 120 --aerof                          # pitching
python app/main.py examples/cow1.jpg --count 120 --aerof --simulation steady
```

There are three simulations, each with its own deck in `aerof/` (Euler, Mach 0.4, 5°
incidence, from the FRG short course):

- `steady`: the steady state (the course's Case1), up to 1000 iterations or until the
  relative residual has dropped by 1e-8. Its residual history is `results.steady/Residual.out`.
- `unsteady`: time-accurate flow past the fixed body for 0.2 s, starting from uniform flow.
- `pitching`: the body pitches ±10° at 5 Hz about its quarter chord for 0.2 s (Case3),
  starting from the steady solution. Asking for `pitching` therefore runs `steady` first.

To run AERO-F again on an existing mesh, without extracting points and meshing again:

```bash
python -m processing.aerof data/cow1/cow1.top                          # pitching (steady first)
python -m processing.aerof data/cow1/cow1.top --simulation unsteady
python -m processing.aerof data/cow1/cow1.top --case cow1.dt2ms        # another case, same mesh
```

Each mesh gets an AERO-F project next to it, laid out like a hand-run AERO-F project:

- `data/cow1/aerof/prepro.sh`, `sources/mesh.top`, `data/`: the mesh, split into one subdomain
  per MPI rank (`partnmesh`, `sower`). Every run does this again first; it takes about a second.
- `data/cow1/aerof/simulations/<case>/`: one folder per case (by default named after the
  mesh), with one set of files per simulation (`steady`, `unsteady`, `pitching`):
  `FluidFile.<simulation>` (the deck), `run.<simulation>.sh` (the solver; output in
  `log.<simulation>.out`, `results.<simulation>/` and `references.<simulation>/`),
  `postpro.<simulation>.sh` (`sower` merge and `xp2exo`, giving
  `postpro.<simulation>/<case>.<simulation>.exo` and a text file per field) and
  `clean.<simulation>.sh`. The scripts also work by hand in the container (`scripts/aerof.sh`),
  e.g. `NPF=8 bash ../../prepro.sh` and then `NPF=8 bash run.steady.sh` for 8 MPI ranks.

A run's restart and result files are stored in the node order of the split it ran on, so they
only fit that split. The scripts check it: `run.pitching.sh` stops if the steady solution is
missing or comes from another split, and `postpro.<simulation>.sh` stops if the mesh has been
split differently since the run. Splitting it again with that run's `NPF` gives the same split.

The decks have the moment point, and the pitching deck its pitch axis, at the body's quarter
chord, measured on the mesh. A case's decks are only written when the case is new, so edit
them to tune the case and run the same command again; each run first removes that
simulation's previous outputs. `--np` sets the number of MPI ranks, and with it the number of
subdomains: any number up to the CPUs Docker can use (by default all of them, up to 16). Results
differ slightly between rank counts (on the cow mesh, by up to 0.003% in the steady forces and
0.03% of the peak lift in the pitching run), so compare cases run with the same `--np`.
Forces are in `results.<simulation>/LiftandDrag.out`:
columns iteration, time (a pseudo-time for `steady`), subcycles, Newton steps, then Lx, Ly,
Lz, the force on the body in the free-stream axes (Lx: drag, along the free stream; Ly: lift,
across it in the x-y plane; Lz: about 0). They are in newtons for the mesh's thickness in z
(the average point spacing), not per unit span.

The container can only use folders that Docker Desktop shares with it. By default those
include your user folder on Windows and macOS, but only your home folder on Linux; keep the
repository there, or add its folder in Docker Desktop (Settings > Resources > File sharing).

From Python: `run_aerof(mesh_path, project, 'pitching')` in `processing/aerof.py` runs
everything and returns the paths of each simulation's Exodus file and force history. On a computer with the
FRG's own AERO-F build (`~/frg/aero_env.sh`), `--native` uses it instead of Docker.

## Folder layout

- `app/`: launcher and command-line options.
- `gui/`: desktop interface, previews, and aerodynamic plots.
- `processing/`: image loading, sampling, meshing, exports, pressure-force analysis, and running
  AERO-F (`aerof.py`).
- `aerof/`: the AERO-F case templates: the decks (`FluidFile.steady`, `.unsteady`,
  `.pitching`) and the prepro/run/postpro/clean scripts.
- `examples/`: sample silhouettes, and their point results in `examples/results/`.
- `data/`: results saved by the app, one folder per image.
- `tests/`: pytest tests.
- `docker/`: AERO-F container recipe (`Dockerfile`) and its environment script.
- `scripts/`: setup and container launch scripts for Linux/macOS (`.sh`) and Windows (`.ps1`).
- `.github/workflows/`: the cloud build of the AERO-F image.

## Input limits

Use clear filled shapes on plain contrasting backgrounds. Photos, shadows,
textures, thick outlines, and clipped shapes may need preprocessing. Images must
be 8-bit; transparent images are composited on white. The trailing edge is the
rightmost point of the pixel outline, not a subpixel aerodynamic calculation, so
mirror images whose trailing edge points left (the GUI's **Flip horizontally**) and
rotate those drawn vertically. Pixel coordinates are not physical dimensions.
