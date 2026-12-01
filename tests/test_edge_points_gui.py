"""GUI regression checks using Qt's offscreen renderer (no dialogs required)."""
import csv
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import pytest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import cv2
import numpy as np
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from gui.main_gui import EdgePointsApp
from processing.aerof import AerofCancelled, AerofError
from processing.edge_points import DATA_DIR
from tests.test_aerof import docker_ready


def rgb_pixels(image):
    """Convert a rendered Qt image to RGB without assuming unpadded rows."""
    image = image.convertToFormat(QImage.Format.Format_RGB888)
    rows = np.frombuffer(image.bits(), dtype=np.uint8).reshape(
        image.height(), image.bytesPerLine())
    return rows[:, :image.width() * 3].reshape(image.height(), image.width(), 3).copy()


class TestGui:
    def setup_method(self):
        self.application = QApplication.instance() or QApplication([])
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.image_path = self.folder / 'airfoil.png'
        # Larger than the preview: exported coordinates must stay in image pixels.
        image = np.full((600, 1200, 3), 255, dtype=np.uint8)
        cv2.fillPoly(image, [np.array([[100, 300], [300, 150],
                                     [1100, 300], [300, 450]])], (0, 0, 0))
        assert cv2.imwrite(str(self.image_path), image)
        self.window = EdgePointsApp(count=100, output=self.folder / 'results')
        self.window.show()
        self.application.processEvents()

    def teardown_method(self):
        self.close_window()
        self.temp.cleanup()

    def close_window(self):
        self.window.update_timer.stop()
        self.window.close()
        self.window.deleteLater()
        self.application.processEvents()

    def test_window_renders_visible_controls(self):
        pixels = rgb_pixels(self.window.grab().toImage())
        assert pixels.shape[0] > 300
        assert pixels.shape[1] > 500
        brightness = pixels.mean(axis=2)
        assert np.count_nonzero(brightness > 150) > pixels.shape[0] * pixels.shape[1] // 4
        assert np.count_nonzero(brightness < 100) > 100
        assert len(np.unique(pixels.reshape(-1, 3), axis=0)) > 20
        assert self.window.slider.isVisible()
        assert self.window.count_label.isVisible()
        assert '100' in self.window.count_label.text()
        assert not self.window.save_button.isEnabled()

    def test_preview_draws_image_points_and_trailing_edge(self):
        self.window.load_path(self.image_path)
        self.application.processEvents()
        pixels = rgb_pixels(self.window.preview.grab().toImage())
        red = (pixels[:, :, 0] > 150) & (pixels[:, :, 1] < 120) & (pixels[:, :, 2] < 120)
        blue = (pixels[:, :, 2] > 150) & (pixels[:, :, 0] < 110) & (pixels[:, :, 1] < 160)
        assert np.count_nonzero(red) > 100
        assert np.count_nonzero(blue) > 15
        assert np.count_nonzero(np.all(pixels > 245, axis=2)) > 1000
        assert self.window.save_button.isEnabled()
        assert self.window.image.shape == (600, 1200, 3)
        points = self.window.boundaries[0]['points']
        assert points.shape == (100, 2)
        np.testing.assert_array_equal(points[0], [1100, 300])

    def test_save_flushes_slider_change_and_preserves_full_resolution(self):
        self.window.load_path(self.image_path)
        self.window.slider.setValue(37)
        # Export before the debounce timer can run.
        destination = self.folder / 'saved'
        with patch('gui.main_gui.QFileDialog.getExistingDirectory', return_value=str(destination)):
            self.window.save_to()
        with (destination / 'points.csv').open(newline='') as file:
            rows = list(csv.DictReader(file))
        summary = json.loads((destination / 'summary.json').read_text())
        assert len(rows) == 37
        assert summary['total_points'] == 37
        assert summary['width'] == 1200
        assert summary['height'] == 600
        assert (float(rows[0]['x']), float(rows[0]['y'])) == (1100, 300)
        assert self.window.boundaries[0]['points'].shape == (37, 2)
        assert (destination / 'annotated.png').is_file()
        assert (destination / 'mask.png').is_file()

    def test_flip_makes_the_other_tip_the_trailing_edge(self):
        self.window.load_path(self.image_path)
        self.window.flip.setChecked(True)   # the left tip at x = 100 moves to x = 1199 - 100
        np.testing.assert_array_equal(self.window.boundaries[0]['points'][0], [1099, 300])

    def test_save_matches_preview_if_source_changes_on_disk(self):
        self.window.load_path(self.image_path)
        expected = self.window.boundaries[0]['points'].copy()
        cv2.imwrite(str(self.image_path), np.full((80, 160, 3), 255, dtype=np.uint8))
        destination = self.folder / 'cached_results'
        with patch('gui.main_gui.QFileDialog.getExistingDirectory', return_value=str(destination)):
            self.window.save_to()
        with (destination / 'points.csv').open(newline='') as file:
            rows = list(csv.DictReader(file))
        actual = np.array([[float(row['x']), float(row['y'])] for row in rows])
        np.testing.assert_allclose(actual, expected, atol=0.000051, rtol=0)
        assert cv2.imread(str(destination / 'annotated.png')).shape == (600, 1200, 3)

    def test_blank_image_clears_points_and_disables_export(self):
        self.window.load_path(self.image_path)
        blank_path = self.folder / 'blank.png'
        cv2.imwrite(str(blank_path), np.full((80, 160, 3), 255, dtype=np.uint8))
        with patch('gui.main_gui.QMessageBox.warning'), patch('gui.main_gui.QMessageBox.critical'):
            self.window.load_path(blank_path)
        assert self.window.boundaries == []
        assert not self.window.save_button.isEnabled()
        assert 'outline' in self.window.status.text().lower()

    def test_malformed_image_cannot_enable_export(self):
        bad_path = self.folder / 'malformed.png'
        bad_path.write_text('This is not an image.')
        with patch('gui.main_gui.QMessageBox.warning'), patch('gui.main_gui.QMessageBox.critical'):
            self.window.load_path(bad_path)
        assert self.window.boundaries == []
        assert not self.window.save_button.isEnabled()

    def test_aerodynamics_tab_loads_pressure_data_and_plots_results(self):
        path = self.folder / 'pressure.csv'
        with path.open('w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['angle_of_attack_deg', 'x', 'y', 'pressure'])
            for angle, bottom_pressure in ((0, 10), (5, 20), (10, 30), (15, 25)):
                for (x, y), pressure in zip(
                        ((0, 0), (1, 0), (1, 1), (0, 1)),
                        (bottom_pressure, bottom_pressure, 0, 0)):
                    writer.writerow([angle, x, y, pressure])

        widget = self.window.aero_results
        widget.load_csv(path)
        assert len(widget.results) == 4
        assert '10°' in widget.stall_label.text()
        assert widget.data_table.rowCount() == 4
        assert widget.data_table.item(2, 0).text() == '10'
        assert len(widget.force_axes.lines) == 2
        assert len(widget.pressure_axes.lines) == 4
        assert 'Processed 4 angle(s)' in widget.status.text()


if __name__ == '__main__':
    pytest.main([__file__])


class TestMeshButton(TestGui):
    def test_mesh_button_saves_top_and_shows_mesh(self):
        self.window.load_path(self.image_path)
        assert self.window.mesh_button.isEnabled()
        destination = self.folder / 'results'  # the output folder passed in setup_method
        no_dialog = AssertionError('Mesh should save without asking for a folder')
        with patch('gui.main_gui.QFileDialog.getExistingDirectory', side_effect=no_dialog):
            self.window.mesh_results()
        self.application.processEvents()
        assert (destination / 'airfoil.top').is_file() # check that files are saved, mesh named after the image
        assert (destination / 'points.csv').is_file()
        assert self.window.tabs.currentWidget() is self.window.mesh_preview
        assert 'tetrahedra' in self.window.status.text()
        pixels = rgb_pixels(self.window.mesh_preview.grab().toImage())
        blue = (pixels[:, :, 2] > 150) & (pixels[:, :, 0] < 110)
        assert np.count_nonzero(blue) > 500
        self.window.mesh_preview.grab().save(str(self.folder / 'mesh_view.png'))

    def test_save_to_changes_where_mesh_is_written(self):
        self.window.load_path(self.image_path)
        chosen = self.folder / 'chosen'
        with patch('gui.main_gui.QFileDialog.getExistingDirectory', return_value=str(chosen)):
            self.window.save_to()
        assert (chosen / 'points.csv').is_file()
        self.window.mesh_results()
        assert (chosen / 'airfoil.top').is_file()
        assert not (self.folder / 'results').exists() # check that the earlier default folder was never written

    def test_default_output_folder_is_data_image_name(self):
        # only checks the path
        window = EdgePointsApp(count=100)
        try:
            window.load_path(self.image_path)
            assert window.output_folder() == DATA_DIR / 'airfoil'
            assert window.save_button.text() == 'Save to…'
        finally:
            window.update_timer.stop()
            window.close()
            window.deleteLater()
            self.application.processEvents()


class FakeRunner:
    """Stands in for processing.aerof.AerofRunner: no Docker; cancel() only sets a flag."""
    def __init__(self, echo=print):
        self.cancelled = threading.Event()

    def cancel(self):
        self.cancelled.set()


class TestRunButton:
    """The Run simulation button, with run_aerof() replaced by stand-ins (the real runs are in test_aerof.py)."""
    setup_method = TestGui.setup_method       # reuse the window set-up without running TestGui's tests again
    teardown_method = TestGui.teardown_method
    close_window = TestGui.close_window

    def start_run(self, fake_run_aerof):
        self.window.load_path(self.image_path)
        self.calls = []
        def run_aerof(mesh_path, project, simulation='pitching', ranks=None, echo=print, runner=None):
            self.calls.append({'mesh_path': mesh_path, 'project': project, 'simulation': simulation, 'ranks': ranks})
            echo('== Running AERO-F: test')
            return fake_run_aerof(runner)
        self.patches = [patch('gui.aerof_worker.AerofRunner', FakeRunner),
                        patch('gui.aerof_worker.run_aerof', run_aerof)]
        for one in self.patches:
            one.start()
        self.window.run_simulation()

    def wait_for_run(self):
        assert self.window.worker.wait(10000)
        for _ in range(20):
            self.application.processEvents()
            if self.window.worker is None:
                break
        for one in self.patches:
            one.stop()
        assert self.window.worker is None

    def test_run_meshes_first_and_reports_the_result(self):
        result = {'simulation': 'pitching', 'ranks': 4, 'exodus': Path('case.exo'), 'forces': Path('forces.out')}
        finished = []
        self.window.simulation_finished.connect(finished.append)
        self.start_run(lambda runner: result)
        mesh_path = self.folder / 'results' / 'airfoil.top'
        assert mesh_path.is_file()                              # meshed before the run
        assert self.window.run_button.text() == 'Stop'
        assert not self.window.mesh_button.isEnabled() and not self.window.slider.isEnabled()
        self.wait_for_run()
        assert self.calls == [{'mesh_path': mesh_path, 'project': self.folder / 'results' / 'aerof',
                               'simulation': 'pitching', 'ranks': None}]
        assert finished == [result] and self.window.simulation is result
        assert 'finished' in self.window.status.text() and 'case.exo' in self.window.status.text()
        assert self.window.run_button.text() == 'Run simulation'
        assert self.window.mesh_button.isEnabled() and self.window.slider.isEnabled()

    def test_stop_button_cancels_the_run(self):
        def wait_until_cancelled(runner):
            assert runner.cancelled.wait(10)
            raise AerofCancelled('stopped')
        self.start_run(wait_until_cancelled)
        self.window.run_simulation()                             # the button now reads Stop
        self.wait_for_run()
        assert self.window.status.text() == 'AERO-F stopped.'
        assert self.window.run_button.text() == 'Run simulation'

    def without_docker_query(self):
        """Stop the window's background question to Docker, so the test sets the CPU count itself."""
        self.window.cpus_query.kill()
        self.window.cpus_query.waitForFinished(1000)
        self.window.query_docker_cpus = lambda: None

    def test_cpu_choices_go_up_to_dockers_cpus(self):
        self.without_docker_query()
        box = self.window.cpus_box
        self.window.set_docker_cpus(None, 'Docker is not running.')
        assert [box.itemText(i) for i in range(box.count())] == ['auto'] and box.currentData() is None
        self.window.set_docker_cpus(48)
        assert box.count() == 48 and box.itemData(47) == 48
        assert box.currentData() == 16                          # default: all of them, up to 16
        box.setCurrentIndex(5)                                  # 6 CPUs
        self.window.set_docker_cpus(8)                          # e.g. Docker Desktop's setting was lowered
        assert box.count() == 8 and box.currentData() == 6      # the choice is kept while it fits
        self.window.set_docker_cpus(4)
        assert box.currentData() == 4

    def test_run_uses_the_chosen_simulation_and_cpus(self):
        box = self.window.simulation_box
        assert [box.itemText(i) for i in range(box.count())] == ['steady (fastest)', 'unsteady', 'pitching (slowest)']
        assert box.currentData() == 'pitching'
        self.without_docker_query()
        self.window.set_docker_cpus(8)
        self.window.cpus_box.setCurrentIndex(2)                 # 3 CPUs
        box.setCurrentIndex(0)                                  # steady
        self.start_run(lambda runner: {'simulation': 'steady', 'ranks': 3, 'exodus': Path('case.exo')})
        assert not box.isEnabled() and not self.window.cpus_box.isEnabled()
        self.wait_for_run()
        assert self.calls[0]['simulation'] == 'steady' and self.calls[0]['ranks'] == 3
        assert box.isEnabled() and self.window.cpus_box.isEnabled()

    @pytest.mark.skipif(not docker_ready(), reason='no Docker or no AERO-F image')
    def test_run_button_runs_steady_in_docker(self):
        # Docker Desktop shares only some folders with containers (on Linux only the home folder), so not pytest's
        # temporary folder: put this project in data/, where the app writes, and remove it afterwards.
        DATA_DIR.mkdir(exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix='pytest-', dir=DATA_DIR))
        try:
            self.window.output = folder
            self.window.load_path(self.image_path)
            while self.window.cpus_query.state() != self.window.cpus_query.ProcessState.NotRunning:
                self.application.processEvents()                # Docker's CPU count: the default choice
            self.window.simulation_box.setCurrentIndex(0)       # steady (fastest)
            self.window.run_simulation()
            assert self.window.worker.wait(600000)
            for _ in range(20):
                self.application.processEvents()
            assert self.window.worker is None, self.window.status.text()
            result = self.window.simulation
            assert result is not None, self.window.status.text()
            assert result['simulation'] == 'steady' and list(result['runs']) == ['steady']
            assert result['exodus'] == folder / 'aerof' / 'simulations' / 'airfoil' / 'postpro.steady' / 'airfoil.steady.exo'
            assert result['exodus'].stat().st_size > 0 and result['forces'].is_file()
            if self.window.docker_cpus is not None:
                assert result['ranks'] == self.window.cpus_box.currentData()
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def test_failure_is_shown(self):
        def fail(runner):
            raise AerofError('Docker is not running')
        with patch('gui.main_gui.QMessageBox.critical') as critical:
            self.start_run(fail)
            self.wait_for_run()
        assert 'Docker is not running' in critical.call_args.args[2]
        assert self.window.status.text() == 'AERO-F failed.'
