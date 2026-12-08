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
from PySide6.QtWidgets import QApplication, QMessageBox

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
        self.window = EdgePointsApp(count=100, output=self.folder / 'results',
                                    presets_path=self.folder / 'presets.json')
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

    def test_aerodynamics_window_loads_fields_and_plots_results(self):
        path = self.folder / 'case.unsteady.exo'
        from tests.test_aero_visualization import write_exodus
        write_exodus(path, scale=40)
        force_path = self.folder / 'LiftandDrag.out'
        force_path.write_text('0 0.0 0 0 1.5 2.5 0\n10 0.1 0 1 1.7 2.8 0\n')
        self.window.aero_button.click()
        self.application.processEvents()
        widget = self.window.aero_results
        widget.load_exodus(path, force_path)
        assert widget.fields['pressure'].shape == (2, 4)
        assert widget.frame_slider.maximum() == 1
        assert len(widget.force_axes.lines) == 3
        initial_levels = widget.field_levels['pressure'].copy()
        assert widget.figure.axes[0].get_xlim() == (18, 22)
        assert widget.figure.axes[0].get_ylim() == (18, 22)
        widget.frame_slider.setValue(1)
        assert widget.frame == 1
        np.testing.assert_array_equal(widget.field_levels['pressure'], initial_levels)
        assert widget.figure.axes[0].get_xlim() == widget.plot_bounds[0]
        assert 't=0.1 s' in widget.frame_label.text()
        assert 'Loaded 2 field frame(s)' in widget.status.text()


class TestAerodynamicsWindow:
    setup_method = TestGui.setup_method
    teardown_method = TestGui.teardown_method
    close_window = TestGui.close_window

    def load_results(self):
        from tests.test_aero_visualization import write_exodus
        path = self.folder / ('long_airfoil_name_' * 8 + '.unsteady.exo')
        write_exodus(path)
        force_path = self.folder / 'LiftandDrag.out'
        force_path.write_text('0 0.0 0 0 1.5 2.5 0\n10 0.1 0 1 1.7 2.8 0\n')
        self.window.aero_results.load_exodus(path, force_path)

    def test_popup_reopens_with_results_and_pauses_when_closed(self):
        popup = self.window.aero_window
        assert not popup.isVisible()
        current_tab = self.window.tabs.currentWidget()
        self.window.aero_button.click()
        self.application.processEvents()
        assert popup.isVisible() and popup.isWindow() and not popup.isModal()
        assert self.window.isEnabled() and self.window.tabs.currentWidget() is current_tab
        self.load_results()
        widget = self.window.aero_results
        widget.frame_slider.setValue(1)
        fields = widget.fields
        widget.toggle_playback()
        assert widget.play_timer.isActive()
        popup.close()
        assert not popup.isVisible()
        assert not widget.play_timer.isActive() and widget.play_button.text() == 'Play'
        self.window.aero_button.click()
        self.application.processEvents()
        assert self.window.aero_window is popup and popup.isVisible()
        assert widget.fields is fields and widget.frame == 1
        self.window.aero_button.click()
        assert self.window.aero_window is popup

    def test_angle_of_attack_readout_follows_the_displayed_frame(self):
        from tests.test_aero_visualization import write_exodus
        widget = self.window.aero_results
        assert widget.angle_label.text() == 'Angle of attack: —'
        case = self.folder / 'case'
        for simulation in ('unsteady', 'pitching'):
            (case / f'postpro.{simulation}').mkdir(parents=True)
            (case / f'FluidFile.{simulation}').write_text('under Inlet {\n  Beta = 5.0;\n}\n')
        fixed = case / 'postpro.unsteady' / 'case.unsteady.exo'
        write_exodus(fixed)
        widget.load_exodus(fixed)
        assert widget.angle_label.text() == 'Angle of attack: 5.00°'
        # Pitching: in the second frame the body has turned 9.15° counter-clockwise, which lowers its nose.
        pitching = case / 'postpro.pitching' / 'case.pitching.exo'
        write_exodus(pitching, rotation=[0, 9.15])
        widget.load_exodus(pitching)
        assert widget.angle_label.text() == 'Angle of attack: 5.00° (inflow 5.00°, pitch +0.00°)'
        widget.frame_slider.setValue(1)
        assert widget.angle_label.text() == 'Angle of attack: -4.15° (inflow 5.00°, pitch -9.15°)'
        self.load_results()   # an .exo file that is not in its case folder
        assert 'unknown' in widget.angle_label.text()

    def test_closing_main_window_closes_popup_and_stops_playback(self):
        self.window.aero_button.click()
        self.load_results()
        self.window.aero_results.toggle_playback()
        self.window.close()
        assert not self.window.aero_window.isVisible()
        assert not self.window.aero_results.play_timer.isActive()

    @pytest.mark.parametrize('size', [(1120, 820), (640, 480)])
    def test_plot_labels_fit_canvas_at_desktop_and_small_window_sizes(self, size):
        self.window.aero_window.resize(*size)
        self.window.aero_button.click()
        self.application.processEvents()
        self.load_results()
        self.application.processEvents()
        widget = self.window.aero_results
        widget.canvas.draw()
        renderer = widget.canvas.get_renderer()
        bounds = widget.figure.bbox
        for axes in widget.figure.axes:
            box = axes.get_tightbbox(renderer)
            assert box.x0 >= bounds.x0 - 1 and box.x1 <= bounds.x1 + 1
            assert box.y0 >= bounds.y0 - 1 and box.y1 <= bounds.y1 + 1
        # Colorbar numbers must remain legible rather than stacking on top of each other.
        for axes in widget.figure.axes[4:]:
            lower, upper = axes.get_ylim()
            boxes = sorted((label.get_window_extent(renderer)
                            for value, label in zip(axes.get_yticks(), axes.get_yticklabels())
                            if lower <= value <= upper), key=lambda box: box.y0)
            assert all(first.y1 < second.y0 for first, second in zip(boxes, boxes[1:]))
        if size == (640, 480):
            assert widget.plot_scroll.horizontalScrollBar().maximum() > 0
            assert widget.plot_scroll.verticalScrollBar().maximum() > 0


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
        def run_aerof(mesh_path, project, simulation='pitching', ranks=None, echo=print, runner=None,
                      velocity=None, angle_of_attack=None):
            self.calls.append({'mesh_path': mesh_path, 'project': project, 'simulation': simulation, 'ranks': ranks,
                               'velocity': velocity, 'angle_of_attack': angle_of_attack})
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
        result = {'simulation': 'unsteady', 'ranks': 4, 'exodus': Path('case.exo'), 'forces': Path('forces.out')}
        finished = []
        self.window.simulation_finished.connect(finished.append)
        self.start_run(lambda runner: result)
        mesh_path = self.folder / 'results' / 'airfoil.top'
        assert mesh_path.is_file()                              # meshed before the run
        assert self.window.run_button.text() == 'Stop'
        assert not self.window.mesh_button.isEnabled() and not self.window.slider.isEnabled()
        assert not self.window.preset_button.isEnabled()
        assert not self.window.save_preset_button.isEnabled() and not self.window.preset_box.isEnabled()
        self.wait_for_run()
        assert self.calls == [{'mesh_path': mesh_path, 'project': self.folder / 'results' / 'aerof',
                               'simulation': 'unsteady', 'ranks': None,
                               'velocity': 65.63, 'angle_of_attack': 5.0}]
        assert finished == [result] and self.window.simulation is result
        assert self.window.aero_window.isVisible()
        assert self.window.tabs.currentWidget() is self.window.mesh_preview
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
        assert self.window.progress_label.text() == 'Stopped'
        assert self.window.progress_bar.value() < self.window.progress_bar.maximum()

    @pytest.mark.parametrize('simulation, phases', [
        ('steady', [('Preprocessing mesh', 1), ('Running AERO-F: steady, 2 MPI ranks', 2),
                    ('Post-processing steady', 3)]),
        ('pitching', [('Preprocessing mesh', 1), ('Running AERO-F: steady, 2 MPI ranks', 2),
                      ('Post-processing steady', 3), ('Running AERO-F: pitching, from the steady solution', 4),
                      ('Post-processing pitching', 5)]),
    ])
    def test_progress_tracks_real_stages_and_completes_after_results(self, simulation, phases):
        release = threading.Event()
        result = {'simulation': simulation, 'ranks': 2, 'exodus': Path('case.exo')}
        def wait_for_result(runner):
            assert release.wait(10)
            return result
        self.window.simulation_box.setCurrentIndex(self.window.simulation_box.findData(simulation))
        self.start_run(wait_for_result)
        try:
            total = len(phases) + 1
            assert self.window.progress_bar.maximum() == total
            assert self.window.progress_bar.value() == 0
            for message, completed in phases:
                self.window.show_progress('== ' + message)
                self.application.processEvents()
                assert self.window.progress_bar.value() == completed
                assert f'Step {completed + 1} of {total}' in self.window.progress_label.text()
                assert self.window.progress_label.width() >= self.window.progress_label.fontMetrics().horizontalAdvance(
                    self.window.progress_label.text())
            self.window.show_progress('== Steady state: relative residual 1.0e-6 after 20 iterations')
            assert self.window.progress_bar.value() == total - 1
        finally:
            release.set()
            self.wait_for_run()
        assert self.window.progress_bar.value() == total
        assert self.window.progress_label.text() == 'Complete · Results ready'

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

    def test_run_uses_the_chosen_simulation_cpus_and_flow_settings(self):
        box = self.window.simulation_box
        assert [box.itemText(i) for i in range(box.count())] == ['steady (fastest)', 'unsteady', 'pitching (slowest)']
        assert box.currentData() == 'unsteady'
        self.without_docker_query()
        self.window.set_docker_cpus(8)
        self.window.cpus_box.setCurrentIndex(2)                 # 3 CPUs
        box.setCurrentIndex(0)                                  # steady
        self.window.velocity_box.setValue(80.0)
        self.window.angle_box.setValue(-3.0)
        self.start_run(lambda runner: {'simulation': 'steady', 'ranks': 3, 'exodus': Path('case.exo')})
        assert not box.isEnabled() and not self.window.cpus_box.isEnabled()
        assert not self.window.velocity_box.isEnabled() and not self.window.angle_box.isEnabled()
        self.wait_for_run()
        assert self.calls[0]['simulation'] == 'steady' and self.calls[0]['ranks'] == 3
        assert self.calls[0]['velocity'] == 80.0 and self.calls[0]['angle_of_attack'] == -3.0
        assert box.isEnabled() and self.window.cpus_box.isEnabled()
        assert self.window.velocity_box.isEnabled() and self.window.angle_box.isEnabled()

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
        assert self.window.progress_label.text() == 'Simulation failed'
        assert self.window.progress_bar.value() < self.window.progress_bar.maximum()


class TestPreset:
    setup_method = TestGui.setup_method
    teardown_method = TestGui.teardown_method
    close_window = TestGui.close_window
    without_docker_query = TestRunButton.without_docker_query

    def test_preset_applies_all_settings_and_refreshes_loaded_points(self):
        self.without_docker_query()
        self.window.set_docker_cpus(8)
        self.window.load_path(self.image_path)
        self.window.slider.setValue(37)
        self.window.update_preview()
        self.window.mesh_path = self.folder / 'old.top'
        self.window.cpus_box.setCurrentIndex(self.window.cpus_box.findData(6))
        self.window.velocity_box.setValue(80.0)
        self.window.angle_box.setValue(-3.0)
        self.window.tabs.setCurrentWidget(self.window.preset_tab)
        self.window.preset_button.click()
        assert self.window.tabs.tabText(self.window.tabs.indexOf(self.window.preset_tab)) == 'Preset'
        assert self.window.slider.value() == 100
        assert self.window.boundaries[0]['points'].shape == (100, 2)
        assert not self.window.update_timer.isActive()
        assert self.window.mesh_path is None
        assert self.window.simulation_box.currentData() == 'steady'
        assert self.window.cpus_box.currentData() == 2
        assert self.window.velocity_box.value() == 80.0 and self.window.angle_box.value() == -3.0
        assert self.window.output == self.folder / 'results'
        assert self.window.worker is None
        assert self.window.preset_status.text() == 'Preset 1 applied.'
        self.window.set_docker_cpus(4)
        assert self.window.cpus_box.currentData() == 2

    @pytest.mark.parametrize('cpus', [None, 1])
    def test_preset_cannot_silently_use_the_wrong_cpu_count(self, cpus):
        self.without_docker_query()
        self.window.set_docker_cpus(cpus)
        self.window.slider.setValue(37)
        assert not self.window.preset_button.isEnabled()
        self.window.apply_preset()
        assert self.window.slider.value() == 37
        assert self.window.simulation_box.currentData() == 'unsteady'
        assert self.window.cpus_box.currentData() != 2

    def save_named_preset(self, name):
        with patch('gui.main_gui.QInputDialog.getText', return_value=(name, True)):
            self.window.save_current_preset()

    def test_saved_preset_restores_all_five_settings_after_reopening(self):
        self.without_docker_query()
        self.window.set_docker_cpus(8)
        self.window.slider.setMaximum(300)
        self.window.slider.setValue(250)
        self.window.simulation_box.setCurrentIndex(self.window.simulation_box.findData('pitching'))
        self.window.cpus_box.setCurrentIndex(self.window.cpus_box.findData(3))
        self.window.velocity_box.setValue(92.5)
        self.window.angle_box.setValue(-6.5)
        self.save_named_preset('My airfoil')
        saved = json.loads(self.window.presets_path.read_text())
        assert saved['My airfoil'] == {'points': 250, 'simulation': 'pitching', 'cpus': 3,
                                      'velocity': 92.5, 'angle_of_attack': -6.5}
        reopened = EdgePointsApp(presets_path=self.window.presets_path)
        try:
            reopened.cpus_query.kill()
            reopened.cpus_query.waitForFinished(1000)
            reopened.query_docker_cpus = lambda: None
            reopened.set_docker_cpus(8)
            reopened.load_path(self.image_path)
            reopened.preset_box.setCurrentText('My airfoil')
            reopened.preset_button.click()
            assert reopened.slider.value() == 250
            assert reopened.boundaries[0]['points'].shape == (250, 2)
            assert reopened.simulation_box.currentData() == 'pitching'
            assert reopened.cpus_box.currentData() == 3
            assert reopened.velocity_box.value() == 92.5 and reopened.angle_box.value() == -6.5
            assert reopened.worker is None
            reopened.set_docker_cpus(2)
            assert not reopened.preset_button.isEnabled()
            assert 'needs 3 CPUs' in reopened.preset_status.text()
        finally:
            reopened.close()
            reopened.deleteLater()
            self.application.processEvents()

    def test_replacing_a_saved_preset_requires_confirmation(self):
        self.without_docker_query()
        self.window.set_docker_cpus(8)
        self.save_named_preset('Cruise')
        original = self.window.presets_path.read_text()
        self.window.velocity_box.setValue(80.0)
        with patch('gui.main_gui.QMessageBox.question', return_value=QMessageBox.StandardButton.No):
            self.save_named_preset('Cruise')
        assert self.window.presets_path.read_text() == original
        with patch('gui.main_gui.QMessageBox.question', return_value=QMessageBox.StandardButton.Yes):
            self.save_named_preset('Cruise')
        assert json.loads(self.window.presets_path.read_text())['Cruise']['velocity'] == 80.0

    @pytest.mark.parametrize('name', ['', '  ', 'Preset 1', 'preset 1'])
    def test_empty_and_builtin_names_are_not_saved(self, name):
        self.without_docker_query()
        self.window.set_docker_cpus(8)
        with patch('gui.main_gui.QMessageBox.warning') as warning:
            self.save_named_preset(name)
        assert warning.called
        assert not self.window.presets_path.exists()

    def test_save_failure_does_not_add_a_preset_to_the_menu(self):
        self.without_docker_query()
        self.window.set_docker_cpus(8)
        with patch('gui.main_gui.save_presets', side_effect=OSError('Read-only folder')), \
             patch('gui.main_gui.QMessageBox.critical') as critical:
            self.save_named_preset('Cruise')
        assert critical.called
        assert self.window.preset_box.findText('Cruise') == -1
        assert not self.window.presets_path.exists()

    @pytest.mark.parametrize('contents', ['not valid JSON', '{"Cruise": {"points": 100}}'])
    def test_unreadable_presets_are_not_silently_overwritten(self, contents):
        self.window.presets_path.write_text(contents)
        reopened = EdgePointsApp(presets_path=self.window.presets_path)
        try:
            reopened.cpus_query.kill()
            reopened.cpus_query.waitForFinished(1000)
            reopened.query_docker_cpus = lambda: None
            reopened.set_docker_cpus(8)
            assert reopened.preset_load_error
            assert not reopened.save_preset_button.isEnabled()
            assert reopened.preset_button.isEnabled()
            reopened.save_current_preset()
            assert self.window.presets_path.read_text() == contents
        finally:
            reopened.close()
            reopened.deleteLater()
            self.application.processEvents()
