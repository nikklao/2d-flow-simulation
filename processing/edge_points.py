"""Extract evenly spaced boundary points from a 2D silhouette image."""
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / 'data' # default output folder


def trailing_edge_index(vertices, direction='right'):
    """Find a contour vertex at the extreme in the chosen image direction.

    For a flat extreme, use the vertex nearest the middle of that edge.
    This is a geometric tip estimate from the thresholded pixel boundary.
    """
    if direction in ('right', 'left'):
        axis = 0  # x coordinates
    elif direction in ('up', 'down'):
        axis = 1  # y coordinates
    else:
        raise ValueError('Trailing edge direction must be right, left, up, or down.')

    coordinates = []
    for vertex in vertices:
        coordinates.append(vertex[axis])
    if direction in ('right', 'down'):
        extreme = max(coordinates)
    else:
        extreme = min(coordinates)

    # For a flat tip, find the middle of its other coordinate range.
    edge_coordinates = []
    for vertex in vertices:
        if vertex[axis] == extreme:
            edge_coordinates.append(vertex[1 - axis])
    midpoint = (min(edge_coordinates) + max(edge_coordinates)) / 2

    tip_index = 0
    smallest_distance = math.inf
    for index in range(len(vertices)):
        vertex = vertices[index]
        if vertex[axis] == extreme:
            distance = abs(vertex[1 - axis] - midpoint)
            if distance < smallest_distance:
                smallest_distance = distance
                tip_index = index
    return tip_index


def validate_sampling(spacing, count):
    """Check the shared point spacing and count options."""
    if spacing <= 0 or not math.isfinite(spacing):
        raise ValueError('Spacing must be a finite positive number.')
    if count is not None:
        if isinstance(count, (bool, np.bool_)):
            raise ValueError('Point count must be an integer of at least 3.')
        if not isinstance(count, (int, np.integer)) or count < 3:
            raise ValueError('Point count must be an integer of at least 3.')


def sample_contour(contour, spacing=10.0, count=None, trailing_edge='right'):
    """Sample by arc length, starting exactly at the calculated trailing edge."""
    validate_sampling(spacing, count)
    # OpenCV stores coordinates in a nested array. Convert it to [x, y] lists.
    vertices = contour.reshape(-1, 2).astype(float).tolist()
    if len(vertices) == 0:
        raise ValueError('The outline is empty.')
    for x, y in vertices:
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError('Outline coordinates must be finite numbers.')

    tip_index = trailing_edge_index(vertices, trailing_edge)
    vertices = vertices[tip_index:] + vertices[:tip_index]
    closed_outline = vertices + [vertices[0]]

    # Measure the change in x and y along each nonzero segment.
    segment_starts = []
    segment_changes = []
    segment_lengths = []
    perimeter = 0.0
    for index in range(len(vertices)):
        start_x, start_y = closed_outline[index]
        end_x, end_y = closed_outline[index + 1]
        dx = end_x - start_x
        dy = end_y - start_y
        segment_length = math.hypot(dx, dy)
        if segment_length > 0:
            segment_starts.append([start_x, start_y])
            segment_changes.append([dx, dy])
            segment_lengths.append(segment_length)
            perimeter += segment_length
    if perimeter == 0:
        raise ValueError('The outline has zero length.')
    if count is None:
        point_count = max(3, math.ceil(perimeter / spacing))
    else:
        point_count = count

    # Walk around the outline, placing points at equal distances along it.
    points = []
    current_segment = 0
    segment_start = 0.0
    for point_id in range(point_count):
        target_distance = point_id * perimeter / point_count
        while (current_segment < len(segment_lengths) - 1
               and target_distance >= segment_start + segment_lengths[current_segment]):
            segment_start += segment_lengths[current_segment]
            current_segment += 1
        fraction = (target_distance - segment_start) / segment_lengths[current_segment]
        start_x, start_y = segment_starts[current_segment]
        dx, dy = segment_changes[current_segment]
        x = start_x + fraction * dx
        y = start_y + fraction * dy
        points.append([x, y])

    # Keep a NumPy array as the return format for the GUI and teammates' code.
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
    if threshold is not None:
        if not isinstance(threshold, (int, np.integer)):
            raise ValueError('Threshold must be an integer from 0 to 255.')
        if threshold < 0 or threshold > 255:
            raise ValueError('Threshold must be an integer from 0 to 255.')
    if min_area < 0 or not math.isfinite(min_area):
        raise ValueError('Minimum area must be finite and nonnegative.')
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Otsu's method chooses a brightness cutoff automatically.
    if threshold is None:
        # OpenCV uses | to combine binary output with automatic thresholding.
        threshold_method = cv2.THRESH_BINARY | cv2.THRESH_OTSU
        brightness_cutoff = 0
    else:
        threshold_method = cv2.THRESH_BINARY
        brightness_cutoff = threshold
    _, mask = cv2.threshold(gray_image, brightness_cutoff, 255, threshold_method)
    if foreground == 'auto':
        border_pixels = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
        dark_object = np.count_nonzero(border_pixels) >= len(border_pixels) / 2
    else:
        dark_object = foreground == 'dark'
    if dark_object:
        mask = cv2.bitwise_not(mask)
    if include_holes:
        contour_mode = cv2.RETR_TREE
    else:
        contour_mode = cv2.RETR_EXTERNAL
    contours, _ = cv2.findContours(mask, contour_mode, cv2.CHAIN_APPROX_NONE)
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
    image_data = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image_data is None:
        raise ValueError(f'Cannot read image: {image_path}')
    if image_data.dtype != np.uint8:
        raise ValueError('Please use an 8-bit PNG or JPEG image.')
    if image_data.ndim == 2:
        return cv2.cvtColor(image_data, cv2.COLOR_GRAY2BGR)
    if image_data.shape[2] == 4:
        # Separate the color and transparency channels of a transparent PNG.
        blue, green, red, opacity = cv2.split(image_data)
        opacity = opacity.astype(float) / 255
        colors_on_white = []
        for color in (blue, green, red):
            # Array arithmetic applies this blend to every pixel in the channel.
            blended_color = color * opacity + 255 * (1 - opacity)
            colors_on_white.append(blended_color.astype(np.uint8))
        return cv2.merge(colors_on_white)
    return image_data


def main(image_path, count=None, output='output', spacing=10.0,
         foreground='auto', threshold=None, min_area=25, include_holes=False,
         trailing_edge='right'):
    """Load an image and return its points, mask, summary, and output folder.

    count is the number of points per outline. If omitted, spacing is used.
    Point 0 is the trailing edge. Set output=None to skip saving files.
    Example: result = main('airfoil.png', count=100, output=None)
    The largest outline is result['boundaries'][0]['points'], an (N, 2) array.
    """
    image_path = Path(image_path)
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
    marked_image = image.copy()
    with (output / 'points.csv').open('w', newline='') as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(['outline_id', 'point_id', 'x', 'y'])
        for outline_id, boundary in enumerate(boundaries):
            for point_id, (x, y) in enumerate(boundary['points']):
                csv_writer.writerow([outline_id, point_id, round(x, 4), round(y, 4)])
                cv2.circle(marked_image, (round(x), round(y)), 2, (0, 0, 255), -1)
    with (output / 'summary.json').open('w') as summary_file:
        json.dump(summary, summary_file, indent=2)
        summary_file.write('\n')
    for name, saved_image in [('annotated.png', marked_image), ('mask.png', mask)]:
        if not cv2.imwrite(str(output / name), saved_image):
            raise OSError(f'Could not save {name}')


def cli(argv=None):
    """Run the command-line interface; Python callers can use main() directly."""
    from app.cli import cli as run_cli

    return run_cli(argv)
