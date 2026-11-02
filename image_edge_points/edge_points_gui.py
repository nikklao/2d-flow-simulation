"""A small Qt desktop interface for choosing an image and boundary point count."""
from pathlib import Path
import sys

import cv2
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QHBoxLayout, QLabel, QMainWindow,
    QMessageBox, QPushButton, QSlider, QVBoxLayout, QWidget,
)

from edge_points import extract_points, load_image, make_summary, save_results as export_results


class PreviewWidget(QWidget):
    """Paint the source image and points using one aspect-preserving transform."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.image = None
        self.boundaries = []
        self.setMinimumSize(300, 220)

    def set_result(self, image, boundaries):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        # Copy the buffer so Qt owns it after the local NumPy array is released.
        self.image = QImage(rgb.data, width, height, rgb.strides[0],
                            QImage.Format.Format_RGB888).copy()
        self.boundaries = boundaries
        self.update()

    def image_rect(self):
        if self.image is None:
            return QRectF()
        # Leave a 16-pixel margin on each side and keep the image's proportions.
        available_width = max(1, self.width() - 32)
        available_height = max(1, self.height() - 32)
        width_scale = available_width / self.image.width()
        height_scale = available_height / self.image.height()
        scale = min(width_scale, height_scale)
        width = self.image.width() * scale
        height = self.image.height() * scale
        left = (self.width() - width) / 2
        top = (self.height() - height) / 2
        return QRectF(left, top, width, height)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('#eef1f5'))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.image is None:
            painter.setPen(QColor('#52606d'))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             'Open an image to preview its points')
            return
        target = self.image_rect()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(target, self.image)
        scale_x = target.width() / self.image.width()
        scale_y = target.height() / self.image.height()

        def position(point):
            # Convert an image pixel's center to its position in the preview.
            x = target.left() + (point[0] + 0.5) * scale_x
            y = target.top() + (point[1] + 0.5) * scale_y
            return QPointF(x, y)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor('#df3038'))
        for boundary in self.boundaries:
            for point in boundary['points']:
                painter.drawEllipse(position(point), 2.8, 2.8)
        painter.setPen(QPen(QColor('white'), 1.5))
        painter.setBrush(QColor('#1864db'))
        for boundary in self.boundaries:
            painter.drawEllipse(position(boundary['points'][0]), 5, 5)


class EdgePointsApp(QMainWindow):
    """Desktop controls that call the reusable functions in edge_points.py."""

    def __init__(self, count=100, output='output', **extraction_options):
        super().__init__()
        if not isinstance(count, int) or isinstance(count, bool) or count < 3:
            raise ValueError('Point count must be an integer of at least 3.')
        self.output = Path(output)
        self.options = extraction_options
        self.image_path = None
        self.image = None
        self.mask = None
        self.boundaries = []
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
        toolbar.addWidget(self.open_button)
        toolbar.addWidget(self.save_button)
        toolbar.addSpacing(16)
        toolbar.addWidget(QLabel('Trailing edge:'))
        self.direction = QComboBox()
        self.direction.addItems(['right', 'left', 'up', 'down'])
        self.direction.setCurrentText(self.options.pop('trailing_edge', 'right'))
        toolbar.addWidget(self.direction)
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
        layout.addWidget(self.preview, 1)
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
        self.image = image
        self.filename.setText(self.image_path.name)
        self.update_preview()

    def schedule_update(self, value=None):
        self.count_label.setText(str(self.slider.value()))
        if self.image is None:
            return
        self.save_button.setEnabled(False)
        self.status.setText('Updating preview…')
        self.update_timer.start()

    def update_preview(self):
        self.update_timer.stop()
        if self.image is None:
            return
        try:
            self.mask, self.boundaries = extract_points(
                self.image, count=self.slider.value(),
                trailing_edge=self.direction.currentText(), **self.options)
            if not self.boundaries:
                raise ValueError('No outlines found. Choose a clear silhouette on a plain background.')
        except (ValueError, cv2.error) as error:
            self.boundaries = []
            self.save_button.setEnabled(False)
            self.status.setText(str(error))
            self.preview.set_result(self.image, [])
            return
        self.count_label.setText(str(self.slider.value()))
        self.save_button.setEnabled(True)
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
        try:
            # Export the same image and coordinates shown in the preview.
            export_results(self.image, self.mask, self.boundaries, summary, destination)
        except (ValueError, OSError, cv2.error) as error:
            QMessageBox.critical(self, 'Could not save results', str(error))
            return
        self.output = destination
        self.status.setText(f"Saved {summary['total_points']} points and images to {destination}")

    def closeEvent(self, event):
        self.update_timer.stop()
        super().closeEvent(event)


def launch_gui(count=100, output='output', **extraction_options):
    """Open the slider interface. Importing the module does not open a window."""
    application = QApplication.instance()
    owns_application = application is None
    if owns_application:
        application = QApplication(sys.argv[:1])
    application.setApplicationName('Image Edge Points')
    window = EdgePointsApp(count=count, output=output, **extraction_options)
    window.show()
    if owns_application:
        return application.exec()
    return window


if __name__ == '__main__':
    launch_gui()
