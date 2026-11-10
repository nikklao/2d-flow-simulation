# 2D image edge points

Load a silhouette image, detect its boundaries, and place evenly spaced points along them. This is the image-extraction component only.

## Simple slider GUI

Run this to open the desktop window (or run `edge_points.py` in VS Code):

```bash
.venv/bin/python edge_points.py
```

1. Click **Open image…** and choose your image.
2. Move the **Points per outline** slider (3–1000 points). The preview updates automatically.
3. Click **Save results…** and choose the folder for `points.csv`, `summary.json`,
   `annotated.png`, and `mask.png`.

Red dots are sampled points; the blue dot is the trailing edge and is included
in the selected count. Use the direction selector if the tip faces left, up,
or down. Preview resizing does not change the exported image coordinates.
The desktop interface uses Qt (`PySide6-Essentials` in `requirements.txt`).
Install the dependencies before launching the GUI, using the setup below.

## Command-line setup and run

Use Python 3.10 or newer. In this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python edge_points.py your_image.png --spacing 10
```

In VS Code, use **Python: Select Interpreter** from the Command Palette and select
this project's `.venv/bin/python`. If you see `ModuleNotFoundError: No module named
'cv2'`, make sure you are using this environment rather than `/usr/bin/python3`.

You can also use the project interpreter directly without activating it:

```bash
.venv/bin/python edge_points.py examples/demo.png --count 100
.venv/bin/python -m unittest -v
```

For exactly 100 points on **each** detected outline:

```bash
python edge_points.py your_image.png --count 100
```

The trailing edge is always included as **point 0**, within the requested count.
By default it is calculated as the contour vertex with maximum x (the rightmost
pixel). If several vertices share that x, the vertex nearest the middle of their
y range is selected. Sampling then proceeds at equal arc-length intervals from
that vertex, so a sharp tip cannot fall between samples. This estimates the tip
of the thresholded silhouette; it does not infer a subpixel aerodynamic tip.

For a tip facing another direction, select the corresponding image extreme:

```bash
python edge_points.py your_image.png --count 100 --trailing-edge left
```

Choices are `right` (default), `left`, `up`, and `down`. The count applies to
each outline, including holes when enabled. Each outline's selected tip and its
point ID are recorded in `summary.json` under `trailing_edge`.

The `output` folder contains:

- `annotated.png`: your image with red boundary points.
- `points.csv`: outline ID, point ID, x, and y for every point.
- `summary.json`: total count, counts per outline, and image dimensions.
- `mask.png`: detected shapes in white on a black background.

Runs overwrite these files. Use `--output another_folder` to keep separate results.

## Use from another Python program

Import `main` and pass the image path and desired point count:

```python
from edge_points import main

result = main("your_image.png", count=100, output="output")
points = result["boundaries"][0]["points"]  # Largest outline, shape (100, 2)
trailing_edge = points[0]                 # [x, y] of the tip
```

Set `output=None` to get the results without saving files. The returned dictionary
contains `boundaries` (largest area first), `mask`, `summary`, and `output` (a
`Path` or `None`). Each boundary has a NumPy `points` array, `perimeter`, and
`area`. Use `points[:, 0]` for x coordinates and `points[:, 1]` for y coordinates.

`main` also accepts `spacing`, `foreground`, `threshold`, `min_area`,
`include_holes`, and `trailing_edge` as keyword arguments. It raises `ValueError`
for invalid input or no detected outlines, and `OSError` for file output failures.
Importing the module does not run extraction. The command-line interface above
continues to work.

## How it works

1. Convert the image to grayscale and separate foreground from background using an automatic brightness threshold.
2. Infer background brightness from border pixels, then trace each object's outer boundary.
3. Measure distance around each closed boundary and interpolate evenly spaced points.
4. Save the coordinates, count, and visual preview.

Coordinates are in original-image pixels: `(0, 0)` is the top-left corner, x increases rightward, and y increases downward. Points follow each boundary in order; the closing point is not repeated. Interpolation produces fractional coordinates. `--spacing 10` uses `ceil(perimeter / 10)` points, with a minimum of three, so actual spacing can be slightly smaller than requested. Spacing follows the pixel outline; diagonal distances between displayed points may be smaller at corners.

## Adjusting extraction

```bash
python edge_points.py your_image.png --foreground dark --threshold 150
python edge_points.py your_image.png --include-holes --min-area 100
```

- `--foreground dark` selects dark objects on a light background; `light` selects the reverse. Default `auto` works best when the border is mostly background.
- `--threshold 150` sets a manual grayscale cutoff (0–255).
- `--include-holes` also samples internal boundaries, such as the center of a ring.
- `--min-area 100` ignores small contours below 100 square pixels (default 25).

Start with a clear filled shape on a plain, contrasting background. Photos, shadows, gradients, and textured backgrounds may need segmentation first. A thick line is treated as a region with boundaries, not as a centerline. Objects touching the image border may produce clipped boundaries. Pixel coordinates do not imply real-world units. Transparent PNGs are composited onto white. Use 8-bit PNG/JPEG images.

`examples/demo.png` is a generated demonstration; `examples/results/` shows its extracted points.

## Project structure

- `edge_points.py`: reusable image loading, point extraction, summaries, and exports.
- `edge_points_cli.py`: command-line argument parsing and launching the GUI.
- `edge_points_gui.py`: desktop window and preview drawing.
- `test_edge_points.py`: processing, exports, validation, and import checks.
- `test_edge_points_gui.py`: GUI rendering and save checks.
- `examples/`: sample image and results.

The image processing functions do not depend on PySide6. Only opening the GUI
loads it. The small `cli()` function in `edge_points.py` keeps the original
`python edge_points.py` command working.

## Connecting to another program

Place `edge_points.py` beside your other program, or keep this project folder
on that program's Python import path. Install NumPy and OpenCV in the same
Python environment. PySide6 is needed only for the desktop interface.

For a file, use `main` with `output=None` to avoid writing files:

```python
from edge_points import main

result = main("examples/demo.png", count=50, output=None)
for boundary in result["boundaries"]:
    points = boundary["points"]
    # Pass this NumPy array of [x, y] rows to the next part of your program.
    print(points.shape)
```

If your program already has an image in memory, skip file loading:

```python
from edge_points import extract_points

# image must be a nonempty NumPy uint8 array shaped (height, width, 3),
# with OpenCV's BGR color order. Convert RGB images to BGR first.
mask, boundaries = extract_points(image, count=50)
```

`extract_points` returns an empty list of boundaries when no outline is found;
`main` raises `ValueError` in that case. Handle `ValueError` and `OSError` in
your calling program when showing errors to a user. Coordinates remain in
original image pixels, regardless of preview size.

## Checking the project

With the dependencies installed, run:

```bash
python -m unittest discover -v
```

The GUI tests use an offscreen window, so no clicking is required. They check
preview drawing, slider and direction changes, and saved coordinates.

## Uploading to GitHub

Upload the Python files, tests, `requirements.txt`, `README.md`, `.gitignore`,
and `examples/`. The ignore file excludes the local `.venv/`, caches, editor
settings, and generated `output/` folder. Sample results in `examples/results/`
are included.

To start a local Git repository and make your first commit:

```bash
git init
git add .
git status
git commit -m "Add image edge point extractor"
```

Then create an empty repository in your GitHub account and follow its commands
for adding a remote and pushing an existing repository. Run the tests before
pushing changes.
