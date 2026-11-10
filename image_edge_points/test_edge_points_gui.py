"""GUI regression checks using Qt's offscreen renderer (no dialogs required)."""
import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import cv2
import numpy as np
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from edge_points_gui import EdgePointsApp


def rgb_pixels(image):
    """Convert a rendered Qt image to RGB without assuming unpadded rows."""
    image = image.convertToFormat(QImage.Format.Format_RGB888)
    rows = np.frombuffer(image.bits(), dtype=np.uint8).reshape(
        image.height(), image.bytesPerLine())
    return rows[:, :image.width() * 3].reshape(image.height(), image.width(), 3).copy()


class GuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.image_path = self.folder / 'airfoil.png'
        # Larger than the preview: exported coordinates must stay in image pixels.
        image = np.full((600, 1200, 3), 255, dtype=np.uint8)
        cv2.fillPoly(image, [np.array([[100, 300], [300, 150],
                                     [1100, 300], [300, 450]])], (0, 0, 0))
        self.assertTrue(cv2.imwrite(str(self.image_path), image))
        self.window = EdgePointsApp(count=100, output=self.folder / 'results')
        self.addCleanup(self.close_window)
        self.window.show()
        self.application.processEvents()

    def close_window(self):
        self.window.update_timer.stop()
        self.window.close()
        self.window.deleteLater()
        self.application.processEvents()

    def test_window_renders_visible_controls(self):
        pixels = rgb_pixels(self.window.grab().toImage())
        self.assertGreater(pixels.shape[0], 300)
        self.assertGreater(pixels.shape[1], 500)
        brightness = pixels.mean(axis=2)
        self.assertGreater(np.count_nonzero(brightness > 150), pixels.shape[0] * pixels.shape[1] // 4)
        self.assertGreater(np.count_nonzero(brightness < 100), 100)
        self.assertGreater(len(np.unique(pixels.reshape(-1, 3), axis=0)), 20)
        self.assertTrue(self.window.slider.isVisible())
        self.assertTrue(self.window.count_label.isVisible())
        self.assertIn('100', self.window.count_label.text())
        self.assertFalse(self.window.save_button.isEnabled())

    def test_preview_draws_image_points_and_trailing_edge(self):
        self.window.load_path(self.image_path)
        self.application.processEvents()
        pixels = rgb_pixels(self.window.preview.grab().toImage())
        red = (pixels[:, :, 0] > 150) & (pixels[:, :, 1] < 120) & (pixels[:, :, 2] < 120)
        blue = (pixels[:, :, 2] > 150) & (pixels[:, :, 0] < 110) & (pixels[:, :, 1] < 160)
        self.assertGreater(np.count_nonzero(red), 100)
        self.assertGreater(np.count_nonzero(blue), 15)
        self.assertGreater(np.count_nonzero(np.all(pixels > 245, axis=2)), 1000)
        self.assertTrue(self.window.save_button.isEnabled())
        self.assertEqual(self.window.image.shape, (600, 1200, 3))
        points = self.window.boundaries[0]['points']
        self.assertEqual(points.shape, (100, 2))
        np.testing.assert_array_equal(points[0], [1100, 300])

    def test_save_flushes_slider_change_and_preserves_full_resolution(self):
        self.window.load_path(self.image_path)
        self.window.slider.setValue(37)
        # Export before the debounce timer can run.
        destination = self.folder / 'saved'
        with patch('edge_points_gui.QFileDialog.getExistingDirectory', return_value=str(destination)):
            self.window.save_results()
        with (destination / 'points.csv').open(newline='') as file:
            rows = list(csv.DictReader(file))
        summary = json.loads((destination / 'summary.json').read_text())
        self.assertEqual(len(rows), 37)
        self.assertEqual(summary['total_points'], 37)
        self.assertEqual(summary['width'], 1200)
        self.assertEqual(summary['height'], 600)
        self.assertEqual((float(rows[0]['x']), float(rows[0]['y'])), (1100, 300))
        self.assertEqual(self.window.boundaries[0]['points'].shape, (37, 2))
        self.assertTrue((destination / 'annotated.png').is_file())
        self.assertTrue((destination / 'mask.png').is_file())

    def test_direction_change_selects_other_tip(self):
        self.window.load_path(self.image_path)
        self.window.direction.setCurrentText('left')
        self.window.update_preview()
        np.testing.assert_array_equal(self.window.boundaries[0]['points'][0], [100, 300])

    def test_save_matches_preview_if_source_changes_on_disk(self):
        self.window.load_path(self.image_path)
        expected = self.window.boundaries[0]['points'].copy()
        cv2.imwrite(str(self.image_path), np.full((80, 160, 3), 255, dtype=np.uint8))
        destination = self.folder / 'cached_results'
        with patch('edge_points_gui.QFileDialog.getExistingDirectory', return_value=str(destination)):
            self.window.save_results()
        with (destination / 'points.csv').open(newline='') as file:
            rows = list(csv.DictReader(file))
        actual = np.array([[float(row['x']), float(row['y'])] for row in rows])
        np.testing.assert_allclose(actual, expected, atol=0.000051, rtol=0)
        self.assertEqual(cv2.imread(str(destination / 'annotated.png')).shape, (600, 1200, 3))

    def test_blank_image_clears_points_and_disables_export(self):
        self.window.load_path(self.image_path)
        blank_path = self.folder / 'blank.png'
        cv2.imwrite(str(blank_path), np.full((80, 160, 3), 255, dtype=np.uint8))
        with patch('edge_points_gui.QMessageBox.warning'), patch('edge_points_gui.QMessageBox.critical'):
            self.window.load_path(blank_path)
        self.assertEqual(self.window.boundaries, [])
        self.assertFalse(self.window.save_button.isEnabled())
        self.assertIn('outline', self.window.status.text().lower())

    def test_malformed_image_cannot_enable_export(self):
        bad_path = self.folder / 'malformed.png'
        bad_path.write_text('This is not an image.')
        with patch('edge_points_gui.QMessageBox.warning'), patch('edge_points_gui.QMessageBox.critical'):
            self.window.load_path(bad_path)
        self.assertEqual(self.window.boundaries, [])
        self.assertFalse(self.window.save_button.isEnabled())


if __name__ == '__main__':
    unittest.main()
