"""Geometry checks and reproducible filled airfoil examples.

Run tests: python -m pytest tests/test_airfoils.py -v
Save examples: python -m tests.test_airfoils --save-examples
"""
import sys
from math import atan, cos, hypot, pi, sin, sqrt
from pathlib import Path
import pytest

import cv2
import numpy as np

from processing.edge_points import extract_points, main


def airfoil(camber=0.0):
    """Build a closed 12%-thick profile with optional 2%-style camber.

    Coordinates use a unit chord and upward-positive y. The thickness
    polynomial has a closed trailing edge; camber peaks at 40% chord.
    """
    upper_surface = []
    lower_surface = []
    camber_position = 0.4
    for index in range(1001):
        # Cosine spacing puts more points near the leading and trailing edges.
        x = (1 - cos(pi * index / 1000)) / 2
        half_thickness = 5 * 0.12 * (
            0.2969 * sqrt(x) - 0.1260 * x - 0.3516 * x**2
            + 0.2843 * x**3 - 0.1036 * x**4)
        if x < camber_position:
            camber_line = camber / camber_position**2 * (2*camber_position*x - x*x)
            slope = 2*camber / camber_position**2 * (camber_position-x)
        else:
            camber_line = camber / (1-camber_position)**2 * (
                1-2*camber_position + 2*camber_position*x - x*x)
            slope = 2*camber / (1-camber_position)**2 * (camber_position-x)
        camber_angle = atan(slope)
        upper_x = x - half_thickness * sin(camber_angle)
        upper_y = camber_line + half_thickness * cos(camber_angle)
        lower_x = x + half_thickness * sin(camber_angle)
        lower_y = camber_line - half_thickness * cos(camber_angle)
        upper_surface.append([upper_x, upper_y])
        lower_surface.append([lower_x, lower_y])

    # Start at the tip, follow the upper surface, then return along the lower.
    upper_surface.reverse()
    return np.array(upper_surface + lower_surface[1:])


def silhouette(camber=0.0):
    """Draw a filled airfoil with a 1000-pixel chord and space around it."""
    profile = airfoil(camber)
    vertices = []
    for x, y in profile:
        pixel_x = 80 + 1000*x
        pixel_y = 180 - 1000*y  # Image y increases downward.
        vertices.append([pixel_x, pixel_y])
    vertices = np.array(vertices)
    image = np.full((360, 1160, 3), 255, dtype=np.uint8)
    cv2.fillPoly(image, [np.rint(vertices).astype(np.int32)], (0, 0, 0))
    return image, vertices


def distance_to_outline(point, vertices):
    """Find the shortest distance from one point to a closed outline."""
    x, y = point
    closest_distance = float('inf')
    for index in range(len(vertices)):
        start_x, start_y = vertices[index]
        end_x, end_y = vertices[(index + 1) % len(vertices)]
        dx = end_x - start_x
        dy = end_y - start_y
        length_squared = dx**2 + dy**2

        # Project the point onto the line, then keep it within this segment.
        if length_squared == 0:
            fraction = 0
        else:
            fraction = ((x - start_x)*dx + (y - start_y)*dy) / length_squared
            fraction = max(0, min(1, fraction))
        nearest_x = start_x + fraction*dx
        nearest_y = start_y + fraction*dy
        distance = hypot(x - nearest_x, y - nearest_y)
        if distance < closest_distance:
            closest_distance = distance
    return closest_distance


@pytest.mark.parametrize('camber, light_airfoil', [
    (0.0, False), (0.0, True), (0.02, False), (0.02, True),
])
def test_both_surfaces_and_geometry(camber, light_airfoil):
    image, expected_outline = silhouette(camber)
    if light_airfoil:
        image = 255-image
    _, boundaries = extract_points(image, count=400)
    assert len(boundaries) == 1
    points = boundaries[0]['points']
    assert points.shape == (400, 2)
    np.testing.assert_array_equal(points[0], [1080, 180])
    # Each extracted point must be within two pixels of the
    # original outline. Check one point at a time using loops.
    outline_vertices = expected_outline.tolist()
    for point in points.tolist():
        distance = distance_to_outline(point, outline_vertices)
        assert distance < 2.0
    # At mid-chord there must be samples on both surfaces.
    middle_y = []
    for x, y in points:
        if abs(x - 580) < 8:
            middle_y.append(y)
    upper_y = min(middle_y)
    lower_y = max(middle_y)
    assert upper_y < 180
    assert lower_y > 180
    measured_camber = 180-(upper_y+lower_y)/2
    if camber == 0:
        assert abs(measured_camber) < 1
    else:
        assert measured_camber > 15
        assert measured_camber < 22
    # Check the gap between neighbors, including last to first.
    allowed_gap = boundaries[0]['perimeter'] / len(points)
    for index in range(len(points)):
        x1, y1 = points[index]
        x2, y2 = points[(index + 1) % len(points)]
        gap = hypot(x2 - x1, y2 - y1)
        assert gap <= allowed_gap + 1e-08


def save_examples():
    # Images go in examples/, their results in examples/results/image_name_results/.
    example_folder = Path(__file__).resolve().parents[1] / 'examples'
    (example_folder / 'results').mkdir(parents=True, exist_ok=True)
    for name, camber in [('symmetric', 0.0), ('cambered', 0.02)]:
        image, _ = silhouette(camber)
        image_path = example_folder / (name+'.png')
        if not cv2.imwrite(str(image_path), image):
            raise OSError(f'Could not write {image_path}')
        result = main(image_path, count=400, output=example_folder / 'results' / (name+'_results'))
        print(f"{name}: {len(result['boundaries'])} outline, "
              f"{result['summary']['total_points']} points")


if __name__ == '__main__':
    if sys.argv[1:] == ['--save-examples']:
        save_examples()
    else:
        pytest.main([__file__])
