# Airfoil edge points

A standalone image-to-points and meshing component for the course milestone. Open a filled
silhouette, preview evenly spaced points along its outline, export coordinates and images,
and generate a mesh. This repository does not include the project's CFD solver.

## Setup

Use Python 3.12 or newer. From this repository's root folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, use `py -3.12 -m venv .venv`, then activate with
`.venv\Scripts\activate` instead. In VS Code, select the `.venv` interpreter.


## Using the GUI

```bash
python milestone_submission/app/main.py
```

1. Click **Open image…** and choose a filled silhouette. Sample images are in
   `milestone_submission/data/examples/`.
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

## Command-line use

Extract points from an image and save results to `output`:

```bash
python milestone_submission/app/main.py milestone_submission/data/examples/airfoils/cambered.png --count 100 --output output
```

To generate a mesh as well, specify a `.top` file with `--mesh`:

```bash
python milestone_submission/app/main.py milestone_submission/data/examples/airfoils/cambered.png --count 100 --output output --mesh output/mesh.top
```

Add `--view-mesh` to open the generated mesh in Gmsh. Mesh generation can also be run
without opening a viewer:

```bash
python milestone_submission/app/main.py path/to/airfoil.png --count 100 --output output --mesh output/mesh.top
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
from milestone_submission.processing.edge_points import main

result = main("airfoil.png", count=100, output=None)
points = result["boundaries"][0]["points"]
```

The largest outline comes first. Each boundary contains a NumPy `points` array,
`perimeter`, and `area`. Set `output=None` to skip saving files. Importing the
processing module does not open the GUI.

## Tests

```bash
python -m pytest milestone_submission/tests -q
```

Tests cover sampling, image loading, exports, input validation, offscreen GUI
rendering, and clean symmetric/cambered airfoil geometry. To regenerate airfoil
examples and their results:

```bash
python -m milestone_submission.tests.test_airfoils --save-examples
```

## Folder layout

- `milestone_submission/app/`: launcher and command-line options.
- `milestone_submission/gui/`: window controls and preview drawing.
- `milestone_submission/processing/`: image loading, sampling, and exports.
- `milestone_submission/data/examples/`: sample silhouettes.
- `milestone_submission/tests/`: pytest tests.

## Input limits

Use clear filled shapes on plain contrasting backgrounds. Photos, shadows,
textures, thick outlines, and clipped shapes may need preprocessing. Images must
be 8-bit; transparent images are composited on white. The trailing edge is
estimated from the selected extreme of the pixel outline, not a subpixel
aerodynamic calculation. Pixel coordinates are not physical dimensions.
