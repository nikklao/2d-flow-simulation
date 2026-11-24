"""Draw the image and sampled points in the desktop window."""
import cv2
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget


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

    def preview_position(self, point, target):
        """Convert an original image coordinate to a point in the preview."""
        scale_x = target.width() / self.image.width()
        scale_y = target.height() / self.image.height()
        x = target.left() + (point[0] + 0.5) * scale_x
        y = target.top() + (point[1] + 0.5) * scale_y
        return QPointF(x, y)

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
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor('#df3038'))
        for boundary in self.boundaries:
            for point in boundary['points']:
                painter.drawEllipse(self.preview_position(point, target), 2.8, 2.8)
        painter.setPen(QPen(QColor('white'), 1.5))
        painter.setBrush(QColor('#1864db'))
        for boundary in self.boundaries:
            painter.drawEllipse(self.preview_position(boundary['points'][0], target), 5, 5)
