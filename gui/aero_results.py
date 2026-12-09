from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import matplotlib.tri as mtri
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow, QPushButton, QScrollArea,
    QSizePolicy, QSlider, QVBoxLayout, QWidget,
)

from processing.aero_visualization import (
    associated_deck, associated_force_history, load_dynamic_pressure, load_exodus_fields, load_force_history,
    load_inflow_angle,
)


def degrees_text(angle, sign=''):
    """Format an angle for the readout, e.g. 5.00° (sign='+' also marks positive angles: +5.00°)."""
    return f'{round(angle, 2) + 0.0:{sign}.2f}°'   # + 0.0: no minus sign on an angle that rounds to zero


class AeroResultsWidget(QWidget):
    """Browse unsteady AERO-F fields and plot the solver's force history."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.fields = None
        self.forces = None
        self.inflow_angle = None   # degrees, from the deck next to the loaded results; None if it was not found
        self.reference_force = None   # N; lift and drag are divided by it to plot coefficients. None if not known
        self.triangulation = None
        self.field_levels = None
        self.plot_bounds = None
        self.frame = 0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        controls = QHBoxLayout()
        self.load_button = QPushButton('Load AERO-F .exo…')
        self.load_button.setProperty('primary', True)
        self.load_button.clicked.connect(self.open_exodus)
        controls.addWidget(self.load_button)
        self.force_button = QPushButton('Load lift/drag…')
        self.force_button.clicked.connect(self.open_forces)
        controls.addWidget(self.force_button)
        self.play_button = QPushButton('Play')
        self.play_button.clicked.connect(self.toggle_playback)
        self.play_button.setEnabled(False)
        controls.addWidget(self.play_button)
        controls.addStretch()
        layout.addLayout(controls)

        self.filename = QLabel('No AERO-F results loaded.')
        self.filename.setTextFormat(Qt.TextFormat.PlainText)
        self.filename.setWordWrap(True)
        self.filename.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.filename)

        navigation = QHBoxLayout()
        navigation.addWidget(QLabel('Frame'))
        self.frame_slider = QSlider()
        self.frame_slider.setOrientation(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.setEnabled(False)
        self.frame_slider.valueChanged.connect(self.show_frame)
        navigation.addWidget(self.frame_slider, 1)
        self.frame_label = QLabel('—')
        self.frame_label.setMinimumWidth(120)
        navigation.addWidget(self.frame_label)
        layout.addLayout(navigation)

        self.figure = Figure(facecolor='#ffffff', layout='constrained')
        self.canvas = FigureCanvasQTAgg(self.figure)
        # Keep labels readable even when a laptop screen cannot fit the full plot grid.
        self.canvas.setMinimumSize(760, 560)
        self.plot_scroll = QScrollArea()
        self.plot_scroll.setWidgetResizable(True)
        self.plot_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.plot_scroll.setWidget(self.canvas)
        layout.addWidget(self.plot_scroll, 1)
        self.status = QLabel(
            'Load an AERO-F .exo file to browse pressure, velocity, and Mach fields.')
        self.status.setWordWrap(True)
        self.status.setObjectName('mutedLabel')
        layout.addWidget(self.status)
        self.angle_label = QLabel()
        self.angle_label.setObjectName('metricCard')
        self.angle_label.setTextFormat(Qt.TextFormat.PlainText)
        self.angle_label.setToolTip(
            "Angle between the incoming flow and the body in the displayed frame: the run's inflow angle (Beta in "
            "the case's FluidFile), plus the body's nose-up pitch in a pitching run.")
        layout.addWidget(self.angle_label, 0, Qt.AlignmentFlag.AlignLeft)
        self.show_angle_of_attack()

        self.play_timer = QTimer(self)
        self.play_timer.setInterval(250)
        self.play_timer.timeout.connect(self.advance_frame)
        self._draw_empty()

    def open_exodus(self):
        path, _ = QFileDialog.getOpenFileName(
            self, 'Open AERO-F field results', '', 'Exodus files (*.exo);;All files (*)')
        if path:
            self.load_exodus(path)

    def open_forces(self):
        path, _ = QFileDialog.getOpenFileName(
            self, 'Open AERO-F lift/drag history', '', 'Text files (*.out *.txt);;All files (*)')
        if path:
            self.load_forces(path)

    def load_run(self, result):
        """Display a completed GUI run and automatically load its force history."""
        self.load_exodus(result['exodus'], result.get('forces'))

    def load_exodus(self, path, force_path=None):
        try:
            fields = load_exodus_fields(path)
        except (OSError, ValueError) as error:
            self.status.setText(str(error))
            return
        self.fields = fields
        self.triangulation = mtri.Triangulation(
            fields['coordinates'][:, 0], fields['coordinates'][:, 1], fields['triangles'])
        self.field_levels = {}
        for name in ('pressure', 'velocity', 'mach'):
            values = fields[name]
            lower, upper = float(values.min()), float(values.max())
            if lower == upper:
                padding = max(abs(lower), 1.0) * 1e-6
                lower -= padding
                upper += padding
            self.field_levels[name] = np.linspace(lower, upper, 25)
        coordinates = fields['coordinates']
        minimum, maximum = coordinates.min(axis=0), coordinates.max(axis=0)
        center = (minimum + maximum) / 2
        domain_span = float((maximum - minimum).max())
        # AERO-F meshes use a large far-field boundary around a unit-chord body.
        # Keep small standalone meshes fully visible, but zoom into large domains.
        view_span = domain_span * 0.1 if domain_span > 5 else domain_span
        half_span = view_span / 2
        self.plot_bounds = (
            (center[0] - half_span, center[0] + half_span),
            (center[1] - half_span, center[1] + half_span),
        )
        self.frame = 0
        self.play_timer.stop()
        self.play_button.setText('Play')
        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, len(fields['times']) - 1)
        self.frame_slider.setValue(0)
        self.frame_slider.blockSignals(False)
        self.frame_slider.setEnabled(len(fields['times']) > 1)
        self.play_button.setEnabled(len(fields['times']) > 1)
        self.filename.setText(Path(path).name)
        self.filename.setToolTip(str(path))
        deck = associated_deck(path)
        try:
            self.inflow_angle = None if deck is None else load_inflow_angle(deck)
        except (OSError, ValueError):
            self.inflow_angle = None
        try:
            dynamic_pressure = None if deck is None else load_dynamic_pressure(deck) # Dynamic pressure is needed to normalize lift and drag 
        except (OSError, ValueError):                                                # to object size and inlet conditions
            dynamic_pressure = None
        self.reference_force = dynamic_pressure * fields['span'] if dynamic_pressure and fields['span'] else None
        self.forces = None
        selected_force_path = force_path or associated_force_history(path)
        force_status = 'Load a LiftandDrag.out file to show forces.' if selected_force_path is None else ''
        if selected_force_path is not None:
            force_error = self.load_forces(selected_force_path, report_errors=False)
            if force_error:
                force_status = f'Field frames loaded; could not load force history: {force_error}'
        self.show_frame(0)
        self.status.setText(
            f'Loaded {len(fields["times"])} field frame(s). '
            f'{force_status or "Lift and drag are shown against time."}')

    def load_forces(self, path, report_errors=True):
        try:
            forces = load_force_history(path)
        except (OSError, ValueError) as error:
            if report_errors:
                self.status.setText(f'Could not load lift/drag history: {error}')
            return str(error)
        self.forces = forces
        self._draw_frame()
        self.status.setText(f'Loaded force history: {Path(path).name}')
        return None

    def show_frame(self, frame):
        if self.fields is None:
            return
        self.frame = int(frame)
        self._draw_frame()

    def show_angle_of_attack(self):
        """Update the readout for the displayed frame."""
        if self.fields is None:
            text = '—'
        elif self.inflow_angle is None:
            text = "unknown (the results are not next to their case's FluidFile)"
        else:
            # The flow runs left to right, so a counter-clockwise rotation of the body lowers its nose.
            pitch = -self.fields['rotation'][self.frame]
            text = degrees_text(self.inflow_angle + pitch)
            if self.fields['rotation'].any():   # a pitching run
                text += f' (inflow {degrees_text(self.inflow_angle)}, pitch {degrees_text(pitch, "+")})'
        self.angle_label.setText(f'Angle of attack: {text}')

    def advance_frame(self):
        if self.fields is not None:
            self.frame_slider.setValue((self.frame + 1) % len(self.fields['times']))

    def toggle_playback(self):
        if self.play_timer.isActive():
            self.play_timer.stop()
            self.play_button.setText('Play')
        else:
            self.play_timer.start()
            self.play_button.setText('Pause')

    def _draw_empty(self):
        self.figure.clear()
        axes = self.figure.subplots()
        axes.set_axis_off()
        axes.text(0.5, 0.5, 'Load an AERO-F .exo result to view field plots.',
                  ha='center', va='center', color='#52647a', transform=axes.transAxes)
        self.canvas.draw()

    def _draw_frame(self):
        if self.fields is None:
            return
        fields = self.fields
        time = fields['times'][self.frame]
        self.figure.clear()
        pressure_axes, velocity_axes, mach_axes, force_axes = self.figure.subplots(2, 2).flat
        plots = (
            (pressure_axes, 'pressure', 'Pressure', 'Pressure (Pa)', 'coolwarm'),
            (velocity_axes, 'velocity', 'Velocity magnitude', 'Velocity (m/s)', 'viridis'),
            (mach_axes, 'mach', 'Mach number', 'Mach', 'plasma'),
        )
        for axes, name, title, colorbar_label, cmap in plots:
            values = fields[name][self.frame]
            contour = axes.tricontourf(
                self.triangulation, values, levels=self.field_levels[name], cmap=cmap)
            colorbar = self.figure.colorbar(contour, ax=axes, pad=0.03,
                                           ticks=MaxNLocator(nbins=5))
            colorbar.set_label(colorbar_label, fontsize=9)
            colorbar.ax.tick_params(labelsize=8)
            axes.set_title(title, fontsize=11)
            axes.set_aspect('equal', adjustable='box')
            axes.set_xlim(*self.plot_bounds[0])
            axes.set_ylim(*self.plot_bounds[1])
            axes.set_xlabel('x (m)', fontsize=9)
            axes.set_ylabel('y (m)', fontsize=9)
            axes.tick_params(labelsize=8)
        coefficients = self.reference_force is not None
        scale = self.reference_force if coefficients else 1.0
        force_axes.set_title('Lift and drag coefficients vs time' if coefficients else 'Lift and drag vs time',
                             fontsize=11)
        self.force_axes = force_axes
        force_axes.set_xlabel('Time (s)', fontsize=9)
        force_axes.set_ylabel('Coefficient' if coefficients else 'Force (N)', fontsize=9) # Use dimensional forces if reference force not available
        force_axes.tick_params(labelsize=8)
        force_axes.grid(True, color='#e8edf4', linewidth=0.8)
        if self.forces is not None:
            force_axes.plot(self.forces['time'], self.forces['lift'] / scale, color='#2563eb', # Divide lift by reference force to normalize
                            linewidth=1.8, label='Lift')
            force_axes.plot(self.forces['time'], self.forces['drag'] / scale, color='#e17b39',
                            linewidth=1.8, label='Drag')
            marker_time = self.forces['time'][-1] if len(fields['times']) == 1 else time
            force_axes.axvline(marker_time, color='#334155', linestyle='--',
                               linewidth=1, label='Field frame')
            force_axes.legend(fontsize=8)
        else:
            force_axes.text(0.5, 0.5, 'Load LiftandDrag.out to plot forces.',
                            ha='center', va='center', transform=force_axes.transAxes)
        self.frame_label.setText(f'{self.frame + 1}/{len(fields["times"])} · t={time:g} s')
        self.show_angle_of_attack()
        self.canvas.draw()


class AeroResultsWindow(QMainWindow):
    """A reusable, non-modal results window with room for the full plot grid."""

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle('Aerodynamics — 2D Flow Studio')
        self.setMinimumSize(640, 480)
        available = (parent.screen() if parent is not None else self.screen()).availableGeometry()
        self.resize(min(1200, int(available.width() * 0.9)),
                    min(900, int(available.height() * 0.9)))
        self.results = AeroResultsWidget(self)
        self.results.setObjectName('content')
        self.setCentralWidget(self.results)

    def closeEvent(self, event):
        # Closing hides the window so loaded results and the selected frame survive reopening.
        self.results.play_timer.stop()
        self.results.play_button.setText('Play')
        super().closeEvent(event)
