# Airfoil edge points

A standalone image-to-points component for a course milestone. Open a filled
silhouette, preview evenly spaced points along its outline, and export coordinates
and images. This repository does not include the team project's mesh generator
or CFD solver.

## Setup

Use Python 3.12 or newer. From this repository's root folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, use `py -3.12 -m venv .venv`, then activate with
`.venv\Scripts\activate` instead. In VS Code, select the `.venv` interpreter.

## Make sure you have the following packages intsalled:
   ### cv2


## Run the GUI

```bash
python milestone_submission/app/main.py
```

1. Click **Open image** and choose a filled silhouette. Sample airfoils are in
   `milestone_submission/data/examples/airfoils/`.
2. Use the slider to choose the number of points per outline.
3. Select the trailing-edge direction: right, left, up, or down.
4. Click **Save results** and choose an output folder.

Red points follow the outline. The blue point is the selected trailing edge and
is included in the point count. Preview resizing does not change coordinates.

## Command-line extraction

```bash
python milestone_submission/app/main.py milestone_submission/data/examples/airfoils/cambered.png --count 100 --output output
```

Use `--spacing 10` instead of `--count` to choose approximate pixel spacing.
Other options include `--trailing-edge left`, `--foreground dark` (or `light`),
`--threshold 150`, `--min-area 100`, and `--include-holes`.

Exports are `points.csv`, `summary.json`, `annotated.png`, and `mask.png`.
CSV columns are `outline_id,point_id,x,y`. Point 0 is the selected trailing edge.
Coordinates use original image pixels: origin at top left, x right, y down.
The closing point is not repeated. Command-line runs replace results in the
chosen folder.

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
