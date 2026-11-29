"""A small Qt desktop interface for choosing an image and boundary point count."""
from pathlib import Path
import sys

import cv2
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel,
    QMainWindow, QMessageBox, QPushButton, QSlider, QTabWidget,
    QVBoxLayout, QWidget, QDoubleSpinBox,
)

from .edge_points_preview import PreviewWidget
from .mesh_preview import MeshWidget
from processing.edge_points import extract_points, load_image, make_summary, save_results as export_results
from processing.geometry import deform_outline


class EdgePointsApp(QMainWindow):
    """Desktop controls that call the reusable functions in edge_points.py."""

    def __init__(self, count=100, output='output', foreground='auto',
                 threshold=None, min_area=25, include_holes=False,
                 trailing_edge='right'):
        super().__init__()
        if not isinstance(count, int) or isinstance(count, bool) or count < 3:
            raise ValueError('Point count must be an integer of at least 3.')
        self.output = Path(output)
        self.foreground = foreground
        self.threshold = threshold
        self.min_area = min_area
        self.include_holes = include_holes
        self.trailing_edge = trailing_edge
        self.image_path = None
        self.source_image = None # image loaded by user
        self.image = None # mirror of image if "Flip" is checked
        self.mask = None
        self.boundaries = []
        self.saved_to = None
        self.setWindowTitle('Image Edge Points')
        self.resize(960, 720)
        self.setMinimumSize(720, 480)
        self.apply_style()
        self.create_widgets(count)
        self.connect_updates()

    def apply_style(self):
        """Set the colors and appearance of the window controls."""
        # Explicit colors keep controls readable in both macOS appearance modes.
        self.setStyleSheet('''
            QMainWindow, QWidget#content { background: #f6f7f9; }
            QLabel { color: #243142; background: transparent; }
            QPushButton, QComboBox {
                color: #243142; background: white; border: 1px solid #cbd2dc;
                border-radius: 5px; padding: 7px 10px;
            }
            QPushButton:hover { background: #edf3ff; }
            QPushButton:disabled { color: #8c96a4; background: #edf0f4; }
            QComboBox QAbstractItemView { color: #243142; background: white; }
            QSlider::groove:horizontal { height: 6px; background: #d7dde6; border-radius: 3px; }
            QSlider::handle:horizontal {
                width: 16px; margin: -5px 0; background: #2563eb; border-radius: 8px;
            }
            QCheckBox { color: #243142; }
            QTabWidget::pane { border: 1px solid #cbd2dc; }
            QTabBar::tab {
                color: #243142; background: #e4e8ee; border: 1px solid #cbd2dc;
                border-bottom: none; border-radius: 4px 4px 0 0; padding: 6px 14px; margin-right: 2px;
            }
            QTabBar::tab:selected { background: white; }
        ''')

    def create_widgets(self, count):
        """Build the buttons, point slider, and image preview."""
        content = QWidget(self)
        content.setObjectName('content')
        self.setCentralWidget(content)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)
        toolbar = QHBoxLayout()
        self.open_button = QPushButton('Open image…')
        self.open_button.clicked.connect(self.open_image)
        self.save_button = QPushButton('Save results…')
        self.save_button.clicked.connect(self.save_results)
        self.save_button.setEnabled(False)
        self.mesh_button = QPushButton('Mesh')
        self.mesh_button.clicked.connect(self.mesh_results)
        self.mesh_button.setEnabled(False)
        self.postprocess_button = QPushButton('Post-process')
        self.postprocess_button.clicked.connect(self.postprocess_result)
        toolbar.addWidget(self.open_button)
        toolbar.addWidget(self.save_button)
        toolbar.addWidget(self.mesh_button)
        toolbar.addWidget(self.postprocess_button)
        toolbar.addSpacing(16)
        toolbar.addWidget(QLabel('Trailing edge:'))
        self.direction = QComboBox()
        self.direction.addItems(['right', 'left', 'up', 'down'])
        self.direction.setCurrentText(self.trailing_edge)
        toolbar.addWidget(self.direction)
        toolbar.addSpacing(16)
        self.flip = QCheckBox('Flip horizontally')
        self.flip.setToolTip('Mirror the image left-right so the flow runs from left to right')
        toolbar.addWidget(self.flip)
        toolbar.addSpacing(16)
        toolbar.addWidget(QLabel('AoA:'))
        self.angle_control = QDoubleSpinBox()
        self.angle_control.setRange(-180, 180)
        self.angle_control.setDecimals(1)
        self.angle_control.setSuffix(' deg')
        toolbar.addWidget(self.angle_control)
        toolbar.addWidget(QLabel('Thickness:'))
        self.thickness_control = QDoubleSpinBox()
        self.thickness_control.setRange(0.25, 4)
        self.thickness_control.setDecimals(2)
        self.thickness_control.setSingleStep(0.05)
        self.thickness_control.setValue(1)
        toolbar.addWidget(self.thickness_control)
        toolbar.addWidget(QLabel('Camber:'))
        self.camber_control = QDoubleSpinBox()
        self.camber_control.setRange(-1, 1)
        self.camber_control.setDecimals(3)
        self.camber_control.setSingleStep(0.01)
        toolbar.addWidget(self.camber_control)
        toolbar.addStretch()
        layout.addLayout(toolbar)
        self.filename = QLabel('Choose a silhouette image to begin.')
        self.filename.setWordWrap(True)
        layout.addWidget(self.filename)

        controls = QHBoxLayout()
        controls.addWidget(QLabel('Points per outline'))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(3, max(1000, count))
        self.slider.setValue(count)
        self.slider.setSingleStep(1)
        self.slider.setAccessibleName('Points per outline')
        controls.addWidget(self.slider, 1)
        self.count_label = QLabel(str(count))
        self.count_label.setMinimumWidth(42)
        self.count_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        controls.addWidget(self.count_label)
        layout.addLayout(controls)
        layout.addWidget(QLabel('Red: boundary points     Blue: trailing-edge point (point 0)'))
        self.preview = PreviewWidget()
        self.mesh_preview = MeshWidget()
        self.tabs = QTabWidget()
        self.tabs.addTab(self.preview, 'Points')
        self.tabs.addTab(self.mesh_preview, 'Mesh')
        layout.addWidget(self.tabs, 1)
        self.status = QLabel('Open an image, then move the slider.')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)


    def connect_updates(self):
        """Connect control changes to a short preview update timer."""

        # Wait briefly after a slider change so dragging stays responsive.
        self.update_timer = QTimer(self)
        self.update_timer.setSingleShot(True)
        self.update_timer.setInterval(120)
        self.update_timer.timeout.connect(self.update_preview)
        self.slider.valueChanged.connect(self.schedule_update)
        self.direction.currentTextChanged.connect(self.schedule_update)
        self.flip.toggled.connect(self.flip_image)
        self.angle_control.valueChanged.connect(self.schedule_update)
        self.thickness_control.valueChanged.connect(self.schedule_update)
        self.camber_control.valueChanged.connect(self.schedule_update)

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, 'Choose an image', '',
            'Image files (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;All files (*)')
        if path:
            self.load_path(path)

    def load_path(self, path):
        try:
            image = load_image(path)
        except (ValueError, OSError, cv2.error) as error:
            QMessageBox.critical(self, 'Could not open image', str(error))
            return
        self.image_path = Path(path)
        self.source_image = image
        self.filename.setText(self.image_path.name)
        self.flip_image()

    def flip_image(self, checked=None):
        """mirror the loaded image about the vertical axis if the box is checked"""
        if self.source_image is None:
            return
        if self.flip.isChecked():
            self.image = cv2.flip(self.source_image, 1)
        else:
            self.image = self.source_image
        self.update_preview()

    def schedule_update(self, value=None):
        self.count_label.setText(str(self.slider.value()))
        if self.image is None:
            return
        self.save_button.setEnabled(False)
        self.mesh_button.setEnabled(False)
        self.status.setText('Updating preview…')
        self.update_timer.start()

    def update_preview(self):
        self.update_timer.stop()
        if self.image is None:
            return
        try:
            self.mask, self.boundaries = extract_points(
                self.image, count=self.slider.value(),
                trailing_edge=self.direction.currentText(),
                foreground=self.foreground, threshold=self.threshold,
                min_area=self.min_area, include_holes=self.include_holes)
            if not self.boundaries:
                raise ValueError('No outlines found. Choose a clear silhouette on a plain background.')
        except (ValueError, cv2.error) as error:
            self.boundaries = []
            self.save_button.setEnabled(False)
            self.mesh_button.setEnabled(False)
            self.status.setText(str(error))
            self.preview.set_result(self.image, [])
            return
        self.count_label.setText(str(self.slider.value()))
        self.save_button.setEnabled(True)
        self.mesh_button.setEnabled(True)
        self.saved_to = None   # results on screen have not been saved yet
        total = 0
        for boundary in self.boundaries:
            total += len(boundary['points'])
        self.status.setText(f'{self.slider.value()} points per outline · '
                            f'{len(self.boundaries)} outline(s) · {total} points total')
        self.preview.set_result(self.image, self.boundaries)

    def save_results(self):
        self.update_preview()
        if not self.boundaries:
            return
        folder = QFileDialog.getExistingDirectory(
            self, 'Save results in folder', str(self.output.parent.resolve()))
        if not folder:
            return
        destination = Path(folder)
        filenames = ('points.csv', 'summary.json', 'annotated.png', 'mask.png')
        existing_results = False
        for name in filenames:
            if (destination / name).exists():
                existing_results = True
                break
        if existing_results:
            answer = QMessageBox.question(
                self, 'Replace existing results?',
                'This folder already contains results. Replace them?',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return
        summary = make_summary(self.image_path, self.image, self.boundaries, self.direction.currentText())
        summary['flipped_horizontally'] = self.flip.isChecked()
        try:
            # Export the same image and coordinates shown in the preview.
            export_results(self.image, self.mask, self.boundaries, summary, destination)
        except (ValueError, OSError, cv2.error) as error:
            QMessageBox.critical(self, 'Could not save results', str(error))
            return
        self.output = destination
        self.saved_to = destination
        self.status.setText(f"Saved {summary['total_points']} points and images to {destination}")

    def mesh_results(self):
        """mesh the largest outline, save mesh.top in the results directory, and display the mesh"""
        if self.saved_to is None:
            self.save_results() # results folder
            if self.saved_to is None:
                return
        from processing.mesh import mesh
        self.status.setText('Meshing…')
        QApplication.processEvents()
        try:
            points = deform_outline(
                self.boundaries[0]['points'],
                angle_of_attack=self.angle_control.value(),
                thickness_scale=self.thickness_control.value(),
                camber_scale=self.camber_control.value())
            nodes, tets, triangles, body = mesh(points, self.saved_to / 'mesh.top')
        except Exception as error:
            QMessageBox.critical(self, 'Could not mesh', str(error))
            self.status.setText('Meshing failed.')
            return
        self.mesh_preview.setMesh(nodes, triangles, body)
        self.tabs.setCurrentWidget(self.mesh_preview)
        self.status.setText(f"Mesh with {len(nodes)} nodes and {len(tets)} tetrahedra "
                            f"saved to {self.saved_to / 'mesh.top'}") # to-do: use the same name as image (e.g. imageName.top) -nl

    def postprocess_result(self):
        """Post-process a result inside the application using PyVista and Matplotlib."""
        path, _ = QFileDialog.getOpenFileName(
            self, 'Choose an aerodynamic result', '',
            'Result files (*.csv *.vt *.vtk *.vtu *.vtp *.pvtu *.ex2 *.exo *.e)')
        if not path:
            return
        output, _ = QFileDialog.getSaveFileName(
            self, 'Save aerodynamic report', str(Path(path).with_suffix('.json')),
            'JSON report (*.json)')
        if not output:
            return
        try:
            from processing.aerodynamics import postprocess
            from processing.visualization import visualize_result
            report = postprocess(path, output=output)
            image_output = str(Path(output).with_suffix('.png'))
            visualize_result(path, image_output)
        except (ValueError, OSError, ImportError) as error:
            QMessageBox.critical(self, 'Could not post-process result', str(error))
            return
        QMessageBox.information(
            self, 'Post-processing complete',
            f"Lift: {report['lift']:.9g}\nDrag: {report['drag']:.9g}\n"
            f"Report: {output}\nVisualization: {Path(output).with_suffix('.png')}")

    def closeEvent(self, event):
        self.update_timer.stop()
        super().closeEvent(event)


def launch_gui(count=100, output='output', foreground='auto', threshold=None,
               min_area=25, include_holes=False, trailing_edge='right'):
    """Open the slider interface. Importing the module does not open a window."""
    application = QApplication.instance()
    owns_application = application is None
    if owns_application:
        application = QApplication(sys.argv[:1])
    application.setApplicationName('Image Edge Points')
    window = EdgePointsApp(
        count=count, output=output, foreground=foreground, threshold=threshold,
        min_area=min_area, include_holes=include_holes, trailing_edge=trailing_edge)
    window.show()
    if owns_application:
        return application.exec()
    return window


if __name__ == '__main__':
    launch_gui()
