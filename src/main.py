import os
import matplotlib.pyplot as plt

from load_image import load_image
from extract_curve import extract_curve
from solver import run_solver

def main():
    """
    Run the complete image-processing workflow.

    :return: None
    """

    # Locate the image relative to this file's project folder.
    project_directory = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    image_path = os.path.join(
        project_directory,
        "images",
        "airfoil.png"
    )

    try:
        # Step 1: Load the image.
        image = load_image(image_path)
        print("Image loaded successfully.")

        # Step 2: Extract the contour.
        curve = extract_curve(image)
        print("Extracted", len(curve), "contour points.")

        # Step 3: Validate and save the geometry.
        run_solver(curve)

        # Step 4: Display the results.
        display_results(image, curve)

    except (OSError, ValueError) as error:
        print("Error:", error)


if __name__ == "__main__":
    main()
