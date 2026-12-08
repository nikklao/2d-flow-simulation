import contextlib
import csv
import io
import subprocess
import sys
from pathlib import Path
import tempfile
import pytest

import cv2
import numpy as np

from processing.edge_points import cli, extract_points, main, sample_contour

#input shape verification & sample point location

class TestSampling:
    def test_sharp_tip(self):
        # Create an outline with a sharp tip at (100, 20).
        vertices = np.array([[10, 20], [25, 10], [100, 20], [25, 30]])
        
        # sample 10 points
        points, _ = sample_contour(vertices, count=10)

        # Check the number of points and the location of the tip.
        assert len(points) == 10
        np.testing.assert_array_equal(points[0], [100, 20])


    def test_flat_right_edge_starts_at_its_middle(self):
        # Create a rectangle with a flat side at the right edge.
        vertices = np.array([[0, 0], [10, 0], [10, 5], [10, 10], [0, 10]])

        # Check that sampling starts at the middle of the right edge.
        points, _ = sample_contour(vertices, count=9)
        np.testing.assert_array_equal(points[0], [10, 5])

    def test_image_extraction(self):
        # Create a white image and draw a black airfoil shape.
        image = np.full((80, 160, 3), 255, dtype=np.uint8)
        vertices = np.array([[10, 40], [40, 20], [145, 40], [40, 60]])
        cv2.fillPoly(image, [vertices], (0, 0, 0))

        # Extract 17 points from the airfoil.
        _, boundaries = extract_points(image, count=17)
        points = boundaries[0]['points']

        # Check the number of points and the rightmost tip.
        assert len(boundaries) == 1
        assert len(points) == 17
        np.testing.assert_array_equal(points[0], [145, 40])



    def test_equal_spacing_on_square_with_repeated_vertices(self):
        # Start at the right-hand midpoint; repeated vertices add no distance.
        contour = np.array([[10, 5], [10, 5], [10, 10], [0, 10],
                            [0, 0], [10, 0], [10, 5]])

        # Sample 8 points aroudn the square
        points, perimeter = sample_contour(contour, count=8)
        expected = [[10, 5], [10, 10], [5, 10], [0, 10],
                    [0, 5], [0, 0], [5, 0], [10, 0]]
        
        assert perimeter == 40
        np.testing.assert_allclose(points, expected)



    def test_holes_are_optional(self):
        # Create 2 rectangles inside of each other.
        image = np.full((100, 100, 3), 255, dtype=np.uint8)
        cv2.rectangle(image, (10, 10), (90, 90), (0, 0, 0), -1)
        cv2.rectangle(image, (30, 30), (70, 70), (255, 255, 255), -1)
        
        # Check contour detection with and without internal holes.
        _, outer = extract_points(image, count=10)
        _, with_holes = extract_points(image, count=10, include_holes=True)

        #With & without holes
        assert len(outer) == 1
        assert len(with_holes) == 2

#testing main function and gui stuff
class TestMain:
    def setup_method(self):
        # Create a temporary folder for test files.
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.image_path = self.folder / 'airfoil.png'
        
        # Create a white image with a black airfoil shape.
        image = np.full((80, 160, 3), 255, dtype=np.uint8)
        vertices = np.array([[10, 40], [40, 20], [145, 40], [40, 60]])
        cv2.fillPoly(image, [vertices], (0, 0, 0))
        
        # Save the image so it can be used in the tests.
        assert cv2.imwrite(str(self.image_path), image)

    def teardown_method(self):
        # Deletes the folder

        self.temp.cleanup()

    def test_core_import_does_not_load_gui_or_parse_arguments(self):
        code = (
            "import sys; import processing.edge_points; "
            "assert 'PySide6' not in sys.modules; "
            "assert 'app.cli' not in sys.modules"
        )
        result = subprocess.run(
            [sys.executable, '-c', code, '--unrelated-program-option'],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        assert result.stdout == ''


    
    def test_main_returns_points(self):
        # Process the test image without saving output files.
        result = main(str(self.image_path), count=17, output=None)

        # Check that 17 points were extracted, starting at the rightmost tip.
        points = result['boundaries'][0]['points']
        assert points.shape == (17, 2)
        np.testing.assert_array_equal(points[0], [145, 40])

        # Check the mask dimensions and confirm no output was requested.
        assert result['mask'].shape == (80, 160)
        assert result['output'] is None


    def test_main_saves_matching_files(self):
        # Process the image and save the results.

        output = self.folder / 'results'
        main(self.image_path, count=17, output=str(output))    
        # Check that all four output files
        assert (output / 'points.csv').is_file()
        assert (output / 'summary.json').is_file()
        assert (output / 'annotated.png').is_file()
        assert (output / 'mask.png').is_file()


        with (output / 'points.csv').open(newline='') as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == 17


    def test_cli_forwards_options(self):
        with contextlib.redirect_stdout(io.StringIO()):
            result = cli([str(self.image_path), '--count', '11', '--output', str(self.folder / 'cli_results')])
        assert result['boundaries'][0]['points'].shape == (11, 2)
        np.testing.assert_array_equal(result['boundaries'][0]['points'][0], [145, 40])   # the rightmost point
        assert (self.folder / 'cli_results' / 'points.csv').is_file()





if __name__ == '__main__':
    pytest.main([__file__])
