
"""Test airfoil image processing and generate example images."""

import sys
from math import atan, cos, pi, sin, sqrt
from pathlib import Path

import cv2
import numpy as np
import pytest

from processing.edge_points import extract_points, main


def airfoil(camber=0.0):
    """Create a NACA-style airfoil with 12% thickness and optional camber."""

    upper_surface = []
    lower_surface = []
    camber_position = 0.4

    # Generate points along the airfoil.
    for index in range(1001):
        x = (1 - cos(pi * index / 1000)) / 2

        # Standard NACA 4-digit airfoil thickness equation.
        half_thickness = 5 * 0.12 * (
            0.2969 * sqrt(x) - 0.1260 * x - 0.3516 * x**2
            + 0.2843 * x**3 - 0.1036 * x**4
        )

        # Calculate the camber and slope.
        if x < camber_position:
            camber_line = camber / camber_position**2 * (
                2 * camber_position * x - x**2
            )
            slope = 2 * camber / camber_position**2 * (
                camber_position - x
            )
        else:
            camber_line = camber / (1 - camber_position)**2 * (
                1 - 2 * camber_position + 2 * camber_position * x - x**2
            )
            slope = 2 * camber / (1 - camber_position)**2 * (
                camber_position - x
            )

        # Calculate upper and lower surface coordinates.
        angle = atan(slope)

        upper_x = x - half_thickness * sin(angle)
        upper_y = camber_line + half_thickness * cos(angle)

        lower_x = x + half_thickness * sin(angle)
        lower_y = camber_line - half_thickness * cos(angle)

        upper_surface.append([upper_x, upper_y])
        lower_surface.append([lower_x, lower_y])

    # Combine the upper and lower surfaces into one outline.
    upper_surface.reverse()
    return np.array(upper_surface + lower_surface[1:])


def silhouette(camber=0.0):
    """Create a black airfoil on a white background."""

    profile = airfoil(camber)
    vertices = []

    # Convert airfoil coordinates to image pixels.
    for x, y in profile:
        pixel_x = 80 + 1000 * x
        pixel_y = 180 - 1000 * y
        vertices.append([pixel_x, pixel_y])

    vertices = np.array(vertices)

    # Create the white background and draw the airfoil.
    image = np.full((360, 1160, 3), 255, dtype=np.uint8)
    cv2.fillPoly(image, [np.rint(vertices).astype(np.int32)], (0, 0, 0))

    return image, vertices


def test_airfoil_extraction():
    """Check that symmetric and cambered airfoils are detected."""

    # Test both airfoil shapes.
    for camber in (0.0, 0.02):
        image, _ = silhouette(camber)

        # Extract 400 points along the airfoil.
        _, boundaries = extract_points(image, count=400)

        # Check that one airfoil is detected.
        assert len(boundaries) == 1
        points = boundaries[0]['points']

        # Check the number of points and trailing edge.
        assert len(points) == 400
        np.testing.assert_array_equal(points[0], [1080, 180])

        # Check that both upper and lower surfaces have points.
        assert min(points[:, 1]) < 180
        assert max(points[:, 1]) > 180


def test_light_airfoil():
    """Check that a white airfoil on a black background is detected."""

    # Create a symmetric airfoil and invert its colors.
    image, _ = silhouette(camber=0.0)
    image = 255 - image

    # Extract 400 points.
    _, boundaries = extract_points(image, count=400)

    # Check that the airfoil was detected correctly.
    assert len(boundaries) == 1
    assert len(boundaries[0]['points']) == 400


def save_examples():
    """Save symmetric and cambered airfoil images and their results."""

    # Create the example output folders.
    example_folder = Path(__file__).resolve().parents[1] / 'examples'
    (example_folder / 'results').mkdir(parents=True, exist_ok=True)

    # Generate symmetric and cambered airfoils.
    for name, camber in [('symmetric', 0.0), ('cambered', 0.02)]:
        image, _ = silhouette(camber)

        # Save the airfoil image.
        image_path = example_folder / (name + '.png')
        if not cv2.imwrite(str(image_path), image):
            raise OSError(f'Could not save {image_path}')

        # Extract 400 points and save the results.
        result = main(
            image_path,
            count=400,
            output=example_folder / 'results' / (name + '_results')
        )

        print(name, ":", result['summary']['total_points'], "points")


if __name__ == '__main__':
    if sys.argv[1:] == ['--save-examples']:
        save_examples()
    else:
        pytest.main([__file__])
