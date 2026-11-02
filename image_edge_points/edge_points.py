"""Extract evenly spaced boundary points from a 2D silhouette image."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def trailing_edge_index(vertices, direction='right'):
    """Find a contour vertex at the extreme in the chosen image direction.

    For a flat extreme, use the vertex nearest the middle of that edge.
    This is a geometric tip estimate from the thresholded pixel boundary.
    """
    # Each vertex contains an x coordinate (column 0) and y coordinate (column 1).
    if direction == 'right':
        axis = 0
        extreme = vertices[:, axis].max()
    elif direction == 'left':
        axis = 0
        extreme = vertices[:, axis].min()
    elif direction == 'down':
        axis = 1
        extreme = vertices[:, axis].max()
    elif direction == 'up':
        axis = 1
        extreme = vertices[:, axis].min()
    else:
        raise ValueError('Trailing edge direction must be right, left, up, or down.')

    candidates = np.flatnonzero(vertices[:, axis] == extreme)
    other_axis = 1 - axis
    edge_coordinates = vertices[candidates, other_axis]
    midpoint = (edge_coordinates.min() + edge_coordinates.max()) / 2
    distances = np.abs(edge_coordinates - midpoint)
    closest = np.argmin(distances)
    return int(candidates[closest])


def validate_sampling(spacing, count):
    """Check the shared point spacing and count options."""
    if spacing <= 0 or not np.isfinite(spacing):
        raise ValueError('Spacing must be a finite positive number.')
    if count is not None and (isinstance(count, (bool, np.bool_)) or
                              not isinstance(count, (int, np.integer)) or count < 3):
        raise ValueError('Point count must be an integer of at least 3.')


def sample_contour(contour, spacing=10.0, count=None, trailing_edge='right'):
    """Sample by arc length, starting exactly at the calculated trailing edge."""
    validate_sampling(spacing, count)
    vertices = contour.reshape(-1, 2).astype(float)
    if not np.isfinite(vertices).all():
        raise ValueError('Outline coordinates must be finite numbers.')
    if len(vertices) == 0:
        raise ValueError('The outline is empty.')
    tip_index = trailing_edge_index(vertices, trailing_edge)
    vertices = np.roll(vertices, -tip_index, axis=0)
    # Add the first vertex at the end to close the outline.
    closed = np.vstack([vertices, vertices[0]])
    segment_vectors = np.diff(closed, axis=0)
    lengths = np.linalg.norm(segment_vectors, axis=1)
    keep = lengths > 0
    starts = closed[:-1][keep]
    vectors = segment_vectors[keep]
    lengths = lengths[keep]
    perimeter = float(lengths.sum())
    if perimeter == 0:
        raise ValueError('The outline has zero length.')
    if count is None:
        point_count = max(3, int(np.ceil(perimeter / spacing)))
    else:
        point_count = count

    # Record the distance along the outline where each segment starts and ends.
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    distances = np.arange(point_count) * perimeter / point_count
    segments = np.searchsorted(cumulative[1:], distances, side='right')

    # Place each point partway along its segment.
    points = []
    for distance, segment in zip(distances, segments):
        fraction = (distance - cumulative[segment]) / lengths[segment]
        point = starts[segment] + vectors[segment] * fraction
        points.append(point)
    return np.array(points), perimeter


def extract_points(image, foreground='auto', threshold=None, min_area=25,
                   include_holes=False, spacing=10.0, count=None,
                   trailing_edge='right'):
    """Return a mask and boundaries from an 8-bit BGR image array.

    Use load_image() first for files, grayscale images, or transparent images.
    This function does not open windows or save files. A blank image returns
    an empty boundaries list. Each boundary has points, perimeter, and area.
    """
    if not isinstance(image, np.ndarray):
        raise ValueError('Image must be a NumPy array; use load_image() for a file path.')
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('Image must be an 8-bit BGR array with three color channels.')
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError('Image must not be empty.')
    validate_sampling(spacing, count)
    if foreground not in ('auto', 'dark', 'light'):
        raise ValueError('Foreground must be auto, dark, or light.')
    if trailing_edge not in ('right', 'left', 'up', 'down'):
        raise ValueError('Trailing edge direction must be right, left, up, or down.')
    if threshold is not None and (not isinstance(threshold, (int, np.integer)) or
                                  not 0 <= threshold <= 255):
        raise ValueError('Threshold must be an integer from 0 to 255.')
    if min_area < 0 or not np.isfinite(min_area):
        raise ValueError('Minimum area must be finite and nonnegative.')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Otsu's method chooses a brightness cutoff automatically.
    if threshold is None:
        flag = cv2.THRESH_BINARY | cv2.THRESH_OTSU
        cutoff = 0
    else:
        flag = cv2.THRESH_BINARY
        cutoff = threshold
    _, mask = cv2.threshold(gray, cutoff, 255, flag)
    if foreground == 'auto':
        border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
        dark_object = np.count_nonzero(border) >= len(border) / 2
    else:
        dark_object = foreground == 'dark'
    if dark_object:
        mask = cv2.bitwise_not(mask)
    if include_holes:
        mode = cv2.RETR_TREE
    else:
        mode = cv2.RETR_EXTERNAL
    contours, _ = cv2.findContours(mask, mode, cv2.CHAIN_APPROX_NONE)
    large_contours = []
    for contour in contours:
        if abs(cv2.contourArea(contour)) >= min_area:
            large_contours.append(contour)

    # Process the largest outline first.
    large_contours.sort(key=cv2.contourArea, reverse=True)
    boundaries = []
    for contour in large_contours:
        points, perimeter = sample_contour(contour, spacing, count, trailing_edge)
        boundaries.append({'points': points, 'perimeter': perimeter,
                           'area': abs(float(cv2.contourArea(contour)))})
    return mask, boundaries


def load_image(image_path):
    """Read an 8-bit image as BGR, compositing transparency onto white."""
    raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f'Cannot read image: {image_path}')
    if raw.dtype != np.uint8:
        raise ValueError('Please use an 8-bit PNG or JPEG image.')
    if raw.ndim == 2:
        return cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    if raw.shape[2] == 4:
        alpha = raw[:, :, 3:4].astype(float) / 255
        return (raw[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    return raw


def main(image_path, count=None, output='output', *, spacing=10.0,
         foreground='auto', threshold=None, min_area=25, include_holes=False,
         trailing_edge='right'):
    """Load an image, extract points, and optionally save the results.

    Example: result = main('airfoil.png', count=100, output=None)

    ``count`` is the exact number of points per outline; when omitted,
    ``spacing`` controls the density. Point 0 is the trailing edge.
    Set ``output`` to a folder to save CSV, JSON, and preview images, or
    to None to use the results in memory without writing files.

    Returns a dict with ``boundaries`` (largest area first), ``mask``,
    ``summary``, and ``output`` (a Path or None). Each boundary contains
    an (N, 2) NumPy ``points`` array, ``perimeter``, and ``area``.
    Raises ValueError for an unreadable/unsupported image or no outlines;
    file output errors raise OSError. Does not parse arguments or exit.
    """
    image_path = Path(image_path)
    if min_area < 0 or not np.isfinite(min_area):
        raise ValueError('Minimum area must be finite and nonnegative.')
    image = load_image(image_path)
    mask, boundaries = extract_points(
        image, foreground=foreground, threshold=threshold, min_area=min_area,
        include_holes=include_holes, spacing=spacing, count=count,
        trailing_edge=trailing_edge)
    if not boundaries:
        raise ValueError('No outlines found. Try foreground="dark"/"light" or a different threshold.')
    summary = make_summary(image_path, image, boundaries, trailing_edge)
    if output is not None:
        output = Path(output)
        save_results(image, mask, boundaries, summary, output)
    return {'boundaries': boundaries, 'mask': mask, 'summary': summary, 'output': output}


def make_summary(image_path, image, boundaries, trailing_edge='right'):
    """Describe extracted points in the original image's pixel coordinates."""
    outlines = []
    total_points = 0
    for outline_id, boundary in enumerate(boundaries):
        points = boundary['points']
        total_points += len(points)
        first_point = points[0]
        outline = {
            'outline_id': outline_id,
            'point_count': len(points),
            'trailing_edge': {
                'point_id': 0,
                'x': float(first_point[0]),
                'y': float(first_point[1]),
            },
            'perimeter_pixels': boundary['perimeter'],
            'area_pixels': boundary['area'],
        }
        outlines.append(outline)

    return {
        'image': str(image_path),
        'width': image.shape[1],
        'height': image.shape[0],
        'coordinate_system': 'pixels; origin top-left; x right; y down',
        'total_points': total_points,
        'trailing_edge_direction': trailing_edge,
        'outlines': outlines,
    }


def save_results(image, mask, boundaries, summary, output):
    """Export an existing extraction, including the GUI's current preview."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    overlay = image.copy()
    with (output / 'points.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['outline_id', 'point_id', 'x', 'y'])
        for outline_id, boundary in enumerate(boundaries):
            for point_id, (x, y) in enumerate(boundary['points']):
                writer.writerow([outline_id, point_id, round(x, 4), round(y, 4)])
                cv2.circle(overlay, (round(x), round(y)), 2, (0, 0, 255), -1)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    for name, pixels in [('annotated.png', overlay), ('mask.png', mask)]:
        if not cv2.imwrite(str(output / name), pixels):
            raise OSError(f'Could not save {name}')


def cli(argv=None):
    """Keep the original command working; argument parsing lives in its own module."""
    from edge_points_cli import cli as run_cli

    return run_cli(argv)


if __name__ == '__main__':
    cli()
