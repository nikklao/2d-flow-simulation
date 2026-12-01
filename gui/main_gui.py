"""A small Qt desktop interface for choosing an image and boundary point count."""
from pathlib import Path
import sys

import cv2
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel,
    QFrame, QMainWindow, QMessageBox, QPushButton, QSlider, QTabWidget,
    QVBoxLayout, QWidget,
)

from .edge_points_preview import PreviewWidget
from .mesh_preview import MeshWidget
from .aero_results import AeroResultsWidget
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
        self.setWindowTitle('2D Flow Studio')
        self.resize(1120, 800)
        self.setMinimumSize(820, 600)
        self.apply_style()
        self.create_widgets(count)
        self.connect_updates()

    def apply_style(self):
        """Set the colors and appearance of the window controls."""
        self.setStyleSheet('''
            QMainWindow, QWidget#content { background: #f3f6fb; }
            QLabel { color: #26364a; background: transparent; }
            QLabel#appTitle { color: #15253b; font-size: 23px; font-weight: 700; }
            QLabel#appSubtitle { color: #718096; font-size: 12px; }
            QLabel#sectionTitle { color: #24364b; font-size: 13px; font-weight: 650; }
            QLabel#mutedLabel { color: #78879a; font-size: 11px; }
            QLabel#countBadge {
                color: #1d4ed8; background: #eaf1ff; border: 1px solid #d5e2ff;
                border-radius: 7px; padding: 5px 10px; font-weight: 700;
            }
            QLabel#metricCard {
                color: #1d4ed8; background: #f5f8ff; border: 1px solid #e1e9f8;
                border-radius: 8px; padding: 10px; font-size: 12px; font-weight: 650;
            }
            QFrame#panel {
                background: #ffffff; border: 1px solid #e1e7f0; border-radius: 11px;
            }
            QFrame#divider { color: #e5eaf1; background: #e5eaf1; max-width: 1px; }
            QPushButton, QComboBox {
                color: #34445a; background: #ffffff; border: 1px solid #d7e0eb;
                border-radius: 7px; padding: 8px 13px; min-height: 18px;
            }
            QPushButton:hover, QComboBox:hover { background: #f5f8ff; border-color: #b7c8e5; }
            QPushButton:pressed { background: #eaf1ff; }
            QPushButton:disabled { color: #9aa6b5; background: #f1f3f6; border-color: #e3e7ed; }
            QPushButton[primary="true"] {
                color: #ffffff; background: #2563eb; border-color: #2563eb; font-weight: 600;
            }
            QPushButton[primary="true"]:hover { background: #1d4ed8; border-color: #1d4ed8; }
            QComboBox QAbstractItemView {
                color: #26364a; background: white; selection-background-color: #eaf1ff;
                selection-color: #1d4ed8; border: 1px solid #d7e0eb;
            }
            QSlider::groove:horizontal { height: 5px; background: #e1e7f0; border-radius: 3px; }
            QSlider::handle:horizontal {
                width: 17px; margin: -6px 0; background: #2563eb;
                border: 2px solid #ffffff; border-radius: 9px;
            }
            QCheckBox { color: #43536a; spacing: 7px; }
            QCheckBox::indicator {
                width: 16px; height: 16px; border: 1px solid #cbd5e1;
                border-radius: 4px; background: #ffffff;
            }
            QCheckBox::indicator:checked { background: #2563eb; border-color: #2563eb; }
            QTabWidget::pane {
                background: #ffffff; border: 1px solid #e1e7f0; border-radius: 9px;
                top: -1px;
            }
            QTabBar::tab {
                color: #718096; background: transparent; border: none;
                border-bottom: 2px solid transparent; padding: 9px 16px; margin-right: 5px;
            }
            QTabBar::tab:hover { color: #2563eb; }
            QTabBar::tab:selected { color: #1d4ed8; border-bottom-color: #2563eb; font-weight: 650; }
            QLabel#statusBar {
                color: #52647a; background: #eaf0f7; border: 1px solid #e0e7f0;
                border-radius: 7px; padding: 8px 11px;
            }
            QTableWidget {
                color: #34445a; background: #ffffff; alternate-background-color: #f7f9fc;
                border: 1px solid #e1e7f0; border-radius: 7px; gridline-color: #edf1f6;
            }
            QHeaderView::section {
                color: #63748a; background: #f5f7fb; border: none;
                border-bottom: 1px solid #e1e7f0; padding: 7px; font-weight: 600;
            }
        ''')

    def create_widgets(self, count):
        """Build the buttons, point slider, and image preview."""
        content = QWidget(self)
        content.setObjectName('content')
        self.setCentralWidget(content)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(24, 20, 24, 18)
        layout.setSpacing(13)

        heading = QHBoxLayout()
        title_block = QVBoxLayout()
        title = QLabel('2D Flow Sim')
        title.setObjectName('appTitle')
        subtitle = QLabel('Prepare silhouettes, build meshes, and inspect aerodynamic results')
        subtitle.setObjectName('appSubtitle')
        title_block.setSpacing(2)
        title_block.addWidget(title)
        title_block.addWidget(subtitle)
        heading.addLayout(title_block)
        heading.addStretch()
        layout.addLayout(heading)

        toolbar_panel = QFrame()
        toolbar_panel.setObjectName('panel')
        toolbar = QHBoxLayout(toolbar_panel)
        toolbar.setContentsMargins(12, 10, 12, 10)
        toolbar.setSpacing(8)
        self.open_button = QPushButton('Open image…')
        self.open_button.setProperty('primary', True)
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
        divider = QFrame()
        divider.setObjectName('divider')
        divider.setFrameShape(QFrame.Shape.VLine)
        toolbar.addWidget(divider)
        direction_label = QLabel('Trailing edge')
        direction_label.setObjectName('mutedLabel')
        toolbar.addWidget(direction_label)
        self.direction = QComboBox()
        self.direction.addItems(['right', 'left', 'up', 'down'])
        self.direction.setCurrentText(self.trailing_edge)
        toolbar.addWidget(self.direction)
        toolbar.addSpacing(4)
        self.flip = QCheckBox('Flip horizontally')
        self.flip.setToolTip('Mirror the image left-right so the flow runs from left to right')
        toolbar.addWidget(self.flip)
        toolbar.addStretch()
        layout.addWidget(toolbar_panel)

        image_panel = QFrame()
        image_panel.setObjectName('panel')
        image_row = QHBoxLayout(image_panel)
        image_row.setContentsMargins(14, 8, 14, 8)
        image_row.setSpacing(9)
        image_label = QLabel('IMAGE')
        image_label.setObjectName('mutedLabel')
        image_row.addWidget(image_label)
        self.filename = QLabel('Choose a silhouette image to begin')
        self.filename.setObjectName('sectionTitle')
        self.filename.setWordWrap(True)
        image_row.addWidget(self.filename, 1)
        layout.addWidget(image_panel)

        points_panel = QFrame()
        points_panel.setObjectName('panel')
        controls = QHBoxLayout()
        controls.setContentsMargins(14, 9, 14, 9)
        controls.setSpacing(12)
        point_label = QLabel('Points per outline')
        point_label.setObjectName('sectionTitle')
        controls.addWidget(point_label)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(3, max(1000, count))
        self.slider.setValue(count)
        self.slider.setSingleStep(1)
        self.slider.setAccessibleName('Points per outline')
        controls.addWidget(self.slider, 1)
        self.count_label = QLabel(str(count))
        self.count_label.setMinimumWidth(42)
        self.count_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.count_label.setObjectName('countBadge')
        controls.addWidget(self.count_label)
        points_panel.setLayout(controls)
        layout.addWidget(points_panel)

        legend = QLabel('Red: boundary points     Blue: trailing-edge point (point 0)')
        legend.setObjectName('mutedLabel')
        layout.addWidget(legend)
        self.preview = PreviewWidget()
        self.mesh_preview = MeshWidget()
        self.aero_results = AeroResultsWidget()
        self.tabs = QTabWidget()
        self.tabs.addTab(self.preview, 'Points')
        self.tabs.addTab(self.mesh_preview, 'Mesh')
        self.tabs.addTab(self.aero_results, 'Aerodynamics')
        layout.addWidget(self.tabs, 1)
        self.status = QLabel('Open an image, then move the slider.')
        self.status.setObjectName('statusBar')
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
    application.setApplicationName('2D Flow Studio')
    window = EdgePointsApp(
        count=count, output=output, foreground=foreground, threshold=threshold,
        min_area=min_area, include_holes=include_holes, trailing_edge=trailing_edge)
    window.show()
    if owns_application:
        return application.exec()
    return window


if __name__ == '__main__':
    launch_gui()
