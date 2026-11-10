import contextlib
import csv
import io
import json
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from edge_points import cli, extract_points, load_image, main, sample_contour


class SamplingTests(unittest.TestCase):
    def test_sharp_tip_included_for_each_count_and_contour_start(self):
        vertices = np.array([[10, 20], [25, 10], [100, 20], [25, 30]])
        for shift in range(len(vertices)):
            for count in (3, 7, 100):
                points, _ = sample_contour(np.roll(vertices, shift, axis=0), count=count)
                self.assertEqual(len(points), count)
                np.testing.assert_array_equal(points[0], [100, 20])
                self.assertEqual(np.count_nonzero(np.all(points == [100, 20], axis=1)), 1)

    def test_flat_edge_and_directions(self):
        vertices = np.array([[0, 0], [10, 0], [10, 5], [10, 10], [0, 10]])
        points, _ = sample_contour(vertices, count=9)
        np.testing.assert_array_equal(points[0], [10, 5])
        for direction, axis, extreme in [('left', 0, 0), ('up', 1, 0), ('down', 1, 10)]:
            points, _ = sample_contour(vertices, count=9, trailing_edge=direction)
            self.assertEqual(points[0, axis], extreme)

    def test_image_extraction_with_count_and_spacing(self):
        image = np.full((80, 160, 3), 255, dtype=np.uint8)
        cv2.fillPoly(image, [np.array([[10, 40], [40, 20], [145, 40], [40, 60]])], (0, 0, 0))
        for options in ({'count': 17}, {'spacing': 12}):
            _, boundaries = extract_points(image, **options)
            self.assertEqual(len(boundaries), 1)
            points = boundaries[0]['points']
            np.testing.assert_array_equal(points[0], [145, 40])
            expected = options.get('count', int(np.ceil(boundaries[0]['perimeter'] / 12)))
            self.assertEqual(len(points), expected)

    def test_invalid_count(self):
        for count in (0, 2, 3.5, True):
            with self.assertRaises(ValueError):
                sample_contour(np.array([[0, 0], [10, 0], [0, 10]]), count=count)

    def test_nonfinite_contour_is_rejected(self):
        for value in (np.nan, np.inf):
            contour = np.array([[0, 0], [10, value], [0, 10]])
            with self.assertRaises(ValueError):
                sample_contour(contour, count=10)

    def test_invalid_image_arrays_raise_clear_errors(self):
        images = [None, 'image.png', np.zeros((10, 10), dtype=np.uint8),
                  np.zeros((10, 10, 4), dtype=np.uint8),
                  np.zeros((10, 10, 3), dtype=float),
                  np.zeros((0, 10, 3), dtype=np.uint8)]
        for image in images:
            with self.subTest(image_type=type(image)), self.assertRaises(ValueError):
                extract_points(image)

    def test_multiple_outlines_are_sorted_by_area(self):
        image = np.full((120, 200, 3), 255, dtype=np.uint8)
        cv2.rectangle(image, (10, 10), (30, 30), (0, 0, 0), -1)
        cv2.rectangle(image, (80, 10), (180, 100), (0, 0, 0), -1)
        _, boundaries = extract_points(image, count=17)
        self.assertEqual(len(boundaries), 2)
        self.assertGreater(boundaries[0]['area'], boundaries[1]['area'])
        for boundary in boundaries:
            self.assertEqual(boundary['points'].shape, (17, 2))

    def test_holes_are_optional(self):
        image = np.full((100, 100, 3), 255, dtype=np.uint8)
        cv2.rectangle(image, (10, 10), (90, 90), (0, 0, 0), -1)
        cv2.rectangle(image, (30, 30), (70, 70), (255, 255, 255), -1)
        _, outer = extract_points(image, count=10)
        _, with_holes = extract_points(image, count=10, include_holes=True)
        self.assertEqual(len(outer), 1)
        self.assertEqual(len(with_holes), 2)


class MainTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.image_path = self.folder / 'airfoil.png'
        image = np.full((80, 160, 3), 255, dtype=np.uint8)
        cv2.fillPoly(image, [np.array([[10, 40], [40, 20], [145, 40], [40, 60]])], (0, 0, 0))
        self.assertTrue(cv2.imwrite(str(self.image_path), image))

    def test_core_import_does_not_load_gui_or_parse_arguments(self):
        code = (
            "import sys; import edge_points; "
            "assert 'PySide6' not in sys.modules; "
            "assert 'edge_points_cli' not in sys.modules"
        )
        result = subprocess.run(
            [sys.executable, '-c', code, '--unrelated-program-option'],
            cwd=Path(__file__).parent, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, '')

    def test_transparent_pixels_are_loaded_on_white(self):
        pixels = np.zeros((20, 20, 4), dtype=np.uint8)
        pixels[5:15, 5:15, 3] = 255
        cv2.imwrite(str(self.image_path), pixels)
        image = load_image(self.image_path)
        np.testing.assert_array_equal(image[0, 0], [255, 255, 255])
        np.testing.assert_array_equal(image[10, 10], [0, 0, 0])
        self.assertEqual(image.shape, (20, 20, 3))

    def test_main_returns_points_without_writing_or_printing(self):
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture):
            result = main(str(self.image_path), count=17, output=None)
        points = result['boundaries'][0]['points']
        self.assertEqual(points.shape, (17, 2))
        np.testing.assert_array_equal(points[0], [145, 40])
        self.assertEqual(result['summary']['total_points'], 17)
        self.assertEqual(result['mask'].shape, (80, 160))
        self.assertIsNone(result['output'])
        self.assertEqual(capture.getvalue(), '')
        self.assertEqual(list(self.folder.iterdir()), [self.image_path])

    def test_main_saves_matching_files(self):
        output = self.folder / 'results'
        result = main(self.image_path, count=17, output=str(output))
        self.assertEqual(result['output'], output)
        self.assertEqual({p.name for p in output.iterdir()},
                         {'points.csv', 'summary.json', 'annotated.png', 'mask.png'})
        with (output / 'points.csv').open(newline='') as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 17)
        self.assertEqual((float(rows[0]['x']), float(rows[0]['y'])), (145, 40))
        self.assertEqual(json.loads((output / 'summary.json').read_text()), result['summary'])

    def test_cli_forwards_options(self):
        with contextlib.redirect_stdout(io.StringIO()):
            result = cli([str(self.image_path), '--count', '11', '--trailing-edge', 'left',
                          '--output', str(self.folder / 'cli_results')])
        self.assertEqual(result['boundaries'][0]['points'].shape, (11, 2))
        np.testing.assert_array_equal(result['boundaries'][0]['points'][0], [10, 40])

    def test_blank_and_unsupported_images_raise_value_error(self):
        for pixels in (np.full((80, 160, 3), 255, dtype=np.uint8),
                       np.zeros((80, 160, 4), dtype=np.uint16)):
            cv2.imwrite(str(self.image_path), pixels)
            with self.assertRaises(ValueError):
                main(self.image_path, count=17, output=None)

    def test_invalid_python_options(self):
        for options in ({'count': 3.5}, {'foreground': 'invalid'},
                        {'trailing_edge': 'invalid'}, {'threshold': 300}, {'min_area': -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                main(self.image_path, output=None, **options)


if __name__ == '__main__':
    unittest.main()
