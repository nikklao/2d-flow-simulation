"""Extract evenly spaced boundary points from a 2D silhouette image."""
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / 'data' # default output folder


def trailing_edge_index(vertices):
    """Find the trailing edge: the rightmost contour vertex (the flow runs from left to right).

    For a flat (vertical) right edge, use the vertex nearest the middle of that edge.
    This is a geometric tip estimate from the thresholded pixel boundary.
    """
    rightmost = max(vertex[0] for vertex in vertices)

    # For a flat tip, find the middle of its y range.
    edge_ys = [vertex[1] for vertex in vertices if vertex[0] == rightmost]
    midpoint = (min(edge_ys) + max(edge_ys)) / 2

    tip_index = 0
    smallest_distance = math.inf
    for index in range(len(vertices)):
        x, y = vertices[index]

        if x == rightmost:
            distance = abs(y - midpoint)

            if distance < smallest_distance:
                smallest_distance = distance
                tip_index = index

    return tip_index


def validate_sampling(spacing, count):
    """Check the shared point spacing and count options."""

    if spacing <= 0:
        raise ValueError('Spacing must be a finite positive number.')
    if count is not None and count < 3:
        raise ValueError('Point count must be an integer of at least 3.')


def sample_contour(contour, spacing=10.0, count=None):
    """Sample by arc length, starting exactly at the trailing edge (the rightmost point)."""
    validate_sampling(spacing, count)
    # OpenCV stores coordinates in a nested array. Convert it to [x, y] lists.
    vertices = contour.reshape(-1, 2).astype(float).tolist()
    if len(vertices) == 0:
        raise ValueError('The outline is empty.')
    
    for x, y in vertices:
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError('Outline coordinates must be finite numbers.')

    tip_index = trailing_edge_index(vertices)
    vertices = vertices[tip_index:] + vertices[:tip_index]
    closed_outline = vertices + [vertices[0]]

    # Measure the change in x and y along each nonzero segment.
    segment_starts = []
    segment_changes = []
    segment_lengths = []
    perimeter = 0.0

    #distance formula for a contour segment: sqrt((x2 - x1)^2 + (y2 - y1)^2)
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

    # NumPy array as the return format for the GUI and teammates' code.
    return np.array(points), perimeter


def extract_points(image, foreground='auto', threshold=None, min_area=25, include_holes=False, spacing=10.0, count=None):
    """
    Find the outlines of objects in an image and sample points along them.
    """

    if not isinstance(image, np.ndarray) or image.ndim != 3:
        raise ValueError("Image must be a color image.")
    if image.dtype != np.uint8 or image.shape[2] != 3:
        raise ValueError("Image must have three 8-bit color channels.")
    
    validate_sampling(spacing, count)
    # Convert the image to grayscale.
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

   # Use automatic thresholding unless a threshold was provided.
    if threshold is None:
        _, mask = cv2.threshold(
            gray_image, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )
    else:
        _, mask = cv2.threshold(
            gray_image, threshold, 255, cv2.THRESH_BINARY
        )

    # Determine whether the object is darker than the background.
    if foreground == 'auto':
        border_pixels = np.concatenate(
            [mask[0], mask[-1], mask[:, 0], mask[:, -1]]
        )
        dark_object = np.count_nonzero(border_pixels) >= len(border_pixels) / 2
    else:
        dark_object = foreground == 'dark'

    # Invert the mask if the object is dark.
    if dark_object:
        mask = cv2.bitwise_not(mask)

    # Choose whether to include internal holes.
    if include_holes:
        contour_mode = cv2.RETR_TREE
    else:
        contour_mode = cv2.RETR_EXTERNAL

    # Find contours using OpenCV.
    contours, _ = cv2.findContours(
        mask, contour_mode, cv2.CHAIN_APPROX_NONE
    )

    # Remove small contours.
    large_contours = []
    for contour in contours:
        if cv2.contourArea(contour) >= min_area:
            large_contours.append(contour)

    # Process the largest contours first.
    large_contours.sort(key=cv2.contourArea, reverse=True)

    # Sample points along each contour.
    boundaries = []
    for contour in large_contours:
        points, perimeter = sample_contour(contour, spacing, count)

        boundaries.append({
            'points': points,
            'perimeter': perimeter,
            'area': float(cv2.contourArea(contour))
        })

    return mask, boundaries


def load_image(image_path):
    """Load an image and convert it to a 3-channel BGR image."""

    # Read the image using OpenCV.
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)

    if image is None:
        raise ValueError("Could not load image.")

    if image.dtype != np.uint8:
        raise ValueError("Image must be 8-bit.")

    # Convert grayscale images to color.
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    # Replace transparent backgrounds with white.
    elif image.shape[2] == 4:
        color = image[:, :, :3]
        alpha = image[:, :, 3:4] / 255.0
        image = (color * alpha + 255 * (1 - alpha)).astype(np.uint8)

    return image


def main(image_path, count=None, output='output', spacing=10.0,
         foreground='auto', threshold=None, min_area=25, include_holes=False):
    """    Process an image, extract boundary points, and optionally save results.
"""
    image_path = Path(image_path)
    image = load_image(image_path)
    mask, boundaries = extract_points(
        image, foreground=foreground, threshold=threshold, min_area=min_area,
        include_holes=include_holes, spacing=spacing, count=count)
    
    if not boundaries:
        raise ValueError('No outlines found. Try foreground="dark"/"light" or a different threshold.')
    summary = make_summary(image_path, image, boundaries)

    if output is not None:
        output = Path(output)
        save_results(image, mask, boundaries, summary, output)
    return {'boundaries': boundaries, 'mask': mask, 'summary': summary, 'output': output}



def make_summary(image_path, image, boundaries):
    """Create a summary of the extracted boundary points."""

    outlines = []
    total_points = 0

    # Go through each detected outline.
    for outline_id, boundary in enumerate(boundaries):
        points = boundary['points']
        total_points += len(points)
        first_point = points[0]

        # Store information about each outline.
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

    # Return the image information and all detected outlines.
    return {
        'image': str(image_path),
        'width': image.shape[1],
        'height': image.shape[0],
        'coordinate_system': 'pixels; origin top-left; x right; y down',
        'total_points': total_points,
        'trailing_edge_direction': 'right',
        'outlines': outlines,
    }




def save_results(image, mask, boundaries, summary, output):
    """Save the extracted points, summary, and images."""

    # Create the output folder if it does not exist.
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    # Copy the image so we can mark the sampled points.
    marked_image = image.copy()

    # Save the point coordinates to a CSV file.
    with (output / 'points.csv').open('w', newline='') as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(['outline_id', 'point_id', 'x', 'y'])

        for outline_id, boundary in enumerate(boundaries):
            for point_id, (x, y) in enumerate(boundary['points']):
                csv_writer.writerow([outline_id, point_id, round(x, 4), round(y, 4)])

                # Draw each sampled point in red on the image.
                cv2.circle(marked_image, (round(x), round(y)), 2, (0, 0, 255), -1)

    # Save the summary information as JSON.
    with (output / 'summary.json').open('w') as summary_file:
        json.dump(summary, summary_file, indent=2)
        summary_file.write('\n')

    # Save the annotated image and binary mask.
    for name, saved_image in [('annotated.png', marked_image), ('mask.png', mask)]:
        if not cv2.imwrite(str(output / name), saved_image):
            raise OSError(f'Could not save {name}')



def cli(argv=None):
    """Run the command-line interface; Python callers can use main() directly."""
    from app.cli import cli as run_cli

    return run_cli(argv)
