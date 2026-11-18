"""Draw the 2D mesh around the body and display it"""
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget


class MeshWidget(QWidget):
    """Draw the tetrahedra close to the body"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.path = None
        self.setMinimumSize(300, 220)

    def setMesh(self, nodes, triangles, body, margin=0.5):
        """Keep the tetrahedra with a center within margin of the body

        note: the `body` is the outline with normalized coordinates returned by mesh(); the window is its
        bounding box (from gmsh) grown by margin chords on every side. A chord is defined as the distance
        between the leading and trailing edge
        """
        xy = nodes[:, :2]
        centre = xy[triangles].mean(axis=1)
        low, high = body.min(axis=0) - margin, body.max(axis=0) + margin
        keep = ((centre > low) & (centre < high)).all(axis=1)
        self.path = QPainterPath()
        for a, b, c in triangles[keep]:
            self.path.moveTo(QPointF(*xy[a]))
            self.path.lineTo(QPointF(*xy[b]))
            self.path.lineTo(QPointF(*xy[c]))
            self.path.closeSubpath()
        self.bounds = self.path.boundingRect()
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('#eef1f5'))
        if self.path is None:
            painter.setPen(QColor('#52606d'))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             'Click "Mesh" to generate and view the mesh')
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        # Fit the kept region in the widget, same scale in x and y, y upward.
        scale = min((self.width() - 32) / self.bounds.width(),
                    (self.height() - 32) / self.bounds.height())
        painter.translate(self.width() / 2, self.height() / 2)
        painter.scale(scale, -scale)
        painter.translate(-self.bounds.center())
        painter.setPen(QPen(QColor('#1864db'), 0))   # width 0 = one pixel at any scale
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(self.path)
