"""A small Qt desktop interface for choosing an image and boundary point count."""
from pathlib import Path
import sys

import cv2
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel,
    QMainWindow, QMessageBox, QPushButton, QSlider, QTabWidget, QVBoxLayout, QWidget,
)

from .edge_points_preview import PreviewWidget
from .mesh_preview import MeshWidget
from processing.edge_points import DATA_DIR, extract_points, load_image, make_summary, save_results as export_results


class EdgePointsApp(QMainWindow):
    """Desktop controls that call the reusable functions in edge_points.py."""

    def __init__(self, count=100, output=None, foreground='auto',
                 threshold=None, min_area=25, include_holes=False,
                 trailing_edge='right'):
        super().__init__()
        if not isinstance(count, int) or isinstance(count, bool) or count < 3:
            raise ValueError('Point count must be an integer of at least 3.')
        self.output = None if output is None else Path(output) # None defaults to data/image_name/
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
        self.save_button = QPushButton('Save to…')
        self.save_button.setToolTip('Choose a different folder for the results (default: data/image_name/)')
        self.save_button.clicked.connect(self.save_to)
        self.save_button.setEnabled(False)
        self.mesh_button = QPushButton('Mesh')
        self.mesh_button.clicked.connect(self.mesh_results)
        self.mesh_button.setEnabled(False)
        toolbar.addWidget(self.open_button)
        toolbar.addWidget(self.save_button)
        toolbar.addWidget(self.mesh_button)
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

    def output_folder(self):
        """Folder for the results: the one chosen with "Save to…", or data/image_name/ by default."""
        if self.output is not None:
            return self.output
        return DATA_DIR / self.image_path.stem

    def save_results(self):
        """save the current points and images to output_folder() without prompting"""
        self.update_preview()  # include a slider change that is still waiting on the timer
        if not self.boundaries:
            return
        destination = self.output_folder()
        summary = make_summary(self.image_path, self.image, self.boundaries, self.direction.currentText())
        summary['flipped_horizontally'] = self.flip.isChecked()
        try:
            export_results(self.image, self.mask, self.boundaries, summary, destination)
        except (ValueError, OSError, cv2.error) as error:
            QMessageBox.critical(self, 'Could not save results', str(error))
            return
        self.saved_to = destination
        self.status.setText(f"Saved {summary['total_points']} points and images to {destination}")

    def save_to(self):
        """prompt for a folder and save the current results there
        (used for the rest of the session)"""
        if not self.boundaries:
            return
        # Start the dialog in the current folder, or its closest parent that exists.
        start = self.output_folder()
        while not start.is_dir():
            start = start.parent
        folder = QFileDialog.getExistingDirectory(self, 'Save to folder', str(start))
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
        self.output = destination
        self.save_results()

    def mesh_results(self):
        """save the points if needed, mesh the largest outline into <image name>.top in the same folder, and display the mesh"""
        if self.saved_to is None:
            self.save_results() # no dialog: saves to output_folder()
            if self.saved_to is None:
                return
        from processing.mesh import mesh
        self.status.setText('Meshing…')
        QApplication.processEvents()
        mesh_path = self.saved_to / f'{self.image_path.stem}.top'
        try:
            nodes, tets, triangles, body = mesh(self.boundaries[0]['points'], mesh_path)
        except Exception as error:
            QMessageBox.critical(self, 'Could not mesh', str(error))
            self.status.setText('Meshing failed.')
            return
        self.mesh_preview.setMesh(nodes, triangles, body)
        self.tabs.setCurrentWidget(self.mesh_preview)
        self.status.setText(f"Mesh with {len(nodes)} nodes and {len(tets)} tetrahedra "
                            f"saved to {mesh_path}")

    def closeEvent(self, event):
        self.update_timer.stop()
        super().closeEvent(event)


def launch_gui(count=100, output=None, foreground='auto', threshold=None,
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
