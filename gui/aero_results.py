"""GUI for loading pressure samples and viewing pressure-force estimates."""
from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import (
    QFileDialog, QHBoxLayout, QLabel, QPushButton, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from processing.aero_post import estimate_stall_angle, load_pressure_csv


class AeroResultsWidget(QWidget):
    """Load pressure results, show integrated forces, and plot the data."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.results = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)
        controls = QHBoxLayout()
        self.load_button = QPushButton('Load pressure CSV…')
        self.load_button.setProperty('primary', True)
        self.load_button.clicked.connect(self.open_csv)
        controls.addWidget(self.load_button)
        self.filename = QLabel('No solver results loaded.')
        controls.addWidget(self.filename, 1)
        layout.addLayout(controls)

        instructions = QLabel(
            'CSV: x, y, pressure; optionally angle_of_attack_deg (or alpha). '
            'List contour points in order for each angle. Coordinates: metres '
            '(x right, y up); pressure: gauge Pa. Forces are per unit span; '
            'pressure-only estimates exclude skin friction.')
        instructions.setWordWrap(True)
        instructions.setObjectName('mutedLabel')
        layout.addWidget(instructions)

        metrics = QHBoxLayout()
        metrics.setSpacing(10)
        self.lift_label = QLabel('PRESSURE LIFT\n—')
        self.drag_label = QLabel('PRESSURE DRAG\n—')
        self.stall_label = QLabel('STALL ESTIMATE\n—')
        for label in (self.lift_label, self.drag_label, self.stall_label):
            label.setWordWrap(True)
            label.setObjectName('metricCard')
            metrics.addWidget(label, 1)
        layout.addLayout(metrics)

        self.data_table = QTableWidget(0, 3)
        self.data_table.setHorizontalHeaderLabels(
            ['Angle of attack (°)', 'Pressure lift (N/m)', 'Pressure drag (N/m)'])
        self.data_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.data_table.setAlternatingRowColors(True)
        self.data_table.verticalHeader().setVisible(False)
        self.data_table.setMinimumHeight(110)
        self.data_table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.data_table)

        self.figure = Figure(facecolor='#ffffff')
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.force_axes, self.pressure_axes = self.figure.subplots(1, 2)
        for axes in (self.force_axes, self.pressure_axes):
            axes.set_facecolor('#ffffff')
            axes.tick_params(colors='#65758b', labelsize=8)
            axes.xaxis.label.set_color('#52647a')
            axes.yaxis.label.set_color('#52647a')
            axes.title.set_color('#26364a')
            axes.title.set_fontweight('semibold')
        layout.addWidget(self.canvas, 1)
        self.status = QLabel('Load a pressure-sample CSV to calculate pressure forces.')
        self.status.setWordWrap(True)
        self.status.setObjectName('mutedLabel')
        layout.addWidget(self.status)

    def open_csv(self):
        path, _ = QFileDialog.getOpenFileName(
            self, 'Open pressure results', '', 'CSV files (*.csv);;All files (*)')
        if path:
            self.load_csv(path)

    def load_csv(self, path):
        try:
            results = load_pressure_csv(path)
        except (OSError, ValueError) as error:
            self.status.setText(f'Could not load pressure results: {error}')
            return
        self.results = results
        self.filename.setText(Path(path).name)
        self.update_results()

    def update_results(self):
        results = self.results
        if not results:
            return
        latest = results[-1]
        self.data_table.setRowCount(len(results))
        for row, result in enumerate(results):
            for column, key in enumerate(('alpha', 'lift', 'drag')):
                self.data_table.setItem(
                    row, column, QTableWidgetItem(f'{result[key]:.8g}'))
        self.lift_label.setText(f'PRESSURE LIFT\n{latest["lift"]:.6g} N/m')
        self.drag_label.setText(f'PRESSURE DRAG\n{latest["drag"]:.6g} N/m')
        stall_angle = estimate_stall_angle(results)
        if stall_angle is None:
            self.stall_label.setText(
                'STALL ESTIMATE\nUnavailable: need 3+ angles and a lift drop')
        else:
            self.stall_label.setText(
                f'STALL ESTIMATE\n{stall_angle:g}° · peak lift before drop')

        self.force_axes.clear()
        angles = [result['alpha'] for result in results]
        lifts = [result['lift'] for result in results]
        drags = [result['drag'] for result in results]
        self.force_axes.plot(
            angles, lifts, 'o-', color='#2563eb', linewidth=2,
            markersize=5, label='Pressure lift')
        self.force_axes.plot(
            angles, drags, 's-', color='#e17b39', linewidth=2,
            markersize=5, label='Pressure drag')
        self.force_axes.set_xlabel('Angle of attack (degrees)')
        self.force_axes.set_ylabel('Force per unit span (N/m)')
        self.force_axes.set_title('Integrated pressure forces')
        self.force_axes.grid(True, color='#e8edf4', linewidth=0.8)
        self.force_axes.legend()

        self.pressure_axes.clear()
        for result in results:
            points = result['points']
            chord = points[:, 0].max() - points[:, 0].min()
            if chord <= 0:
                raise ValueError('Contour must have a non-zero x chord for plotting.')
            x_over_c = (points[:, 0] - points[:, 0].min()) / chord
            self.pressure_axes.plot(
                x_over_c, result['pressure'], '.-', linewidth=1.5,
                label=f'{result["alpha"]:g}°')
        self.pressure_axes.set_xlabel('x/c')
        self.pressure_axes.set_ylabel('Gauge pressure (Pa)')
        self.pressure_axes.set_title('Surface pressure samples')
        self.pressure_axes.grid(True, color='#e8edf4', linewidth=0.8)
        if len(results) <= 8:
            self.pressure_axes.legend(title='AoA')
        self.figure.tight_layout()
        self.canvas.draw()
        self.status.setText(
            f'Processed {len(results)} angle(s); displayed forces for '
            f'{latest["alpha"]:g}°. Stall is estimated from peak lift, not '
            'directly detected flow separation.')
