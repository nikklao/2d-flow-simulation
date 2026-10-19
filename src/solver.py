import os
import csv
import numpy as np


def validate_curve(curve):
    """
    Validate basic properties of an extracted contour.

    :param curve: Array of (x, y) coordinates.
    :type curve: numpy.ndarray
    :return: True if the basic checks pass.
    :rtype: bool
    """

    # Check coordinate array dimensions.
    if curve.ndim != 2 or curve.shape[1] != 2:
        print("ERROR: Curve must contain x and y coordinates.")
        return False

    # Check the number of points.
    if len(curve) < 10:
        print("ERROR: Too few contour points.")
        return False

    # Check for invalid coordinate values.
    if not np.isfinite(curve).all():
        print("ERROR: Curve contains invalid coordinates.")
        return False

    # Check that the shape has width and height.
    if np.ptp(curve[:, 0]) == 0:
        print("ERROR: Curve has zero width.")
        return False

    if np.ptp(curve[:, 1]) == 0:
        print("ERROR: Curve has zero height.")
        return False

    # Check that the contour is closed.
    distance = np.linalg.norm(curve[0] - curve[-1])

    if distance > 1.5:
        print("ERROR: Curve endpoints do not match.")
        return False

    print("Geometry validation passed.")
    return True


def save_curve(curve, output_path="output/airfoil_points.csv"):
    """
    Save contour coordinates to a CSV file.

    :param curve: Array of (x, y) coordinates.
    :type curve: numpy.ndarray
    :param output_path: Destination CSV path.
    :type output_path: str
    :return: None
    """

    # Create the output directory if necessary.
    directory = os.path.dirname(output_path)

    if directory:
        os.makedirs(directory, exist_ok=True)

    # Write the coordinates.
    with open(output_path, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow(["x", "y"])

        for point in curve:
            writer.writerow([
                f"{point[0]:.8f}",
                f"{point[1]:.8f}"
            ])

    print("Coordinates saved to:", output_path)


def run_solver(curve):
    """
    Validate and save geometry for the next stage.

    :param curve: Extracted contour coordinates.
    :type curve: numpy.ndarray
    :return: None
    """

    if not validate_curve(curve):
        print("Geometry must be corrected before proceeding.")
        return

    save_curve(curve)

    print("Geometry is ready for mesh generation.")
    print("AERO-F execution is not implemented yet.")
