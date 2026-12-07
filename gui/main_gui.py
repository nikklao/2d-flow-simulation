"""A small Qt desktop interface for choosing an image and boundary point count."""
from pathlib import Path
import sys

import cv2
from PySide6.QtCore import QEvent, QProcess, QStandardPaths, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel,
    QFormLayout, QFrame, QInputDialog, QMainWindow, QMessageBox, QProgressBar, QPushButton, QSizePolicy, QSlider, QTabWidget,
    QVBoxLayout, QWidget,
)

from .edge_points_preview import PreviewWidget
from .mesh_preview import MeshWidget
from .aero_results import AeroResultsWindow
from .aerof_worker import AerofWorker
from .presets import load_presets, save_presets
from processing.aerof import choose_ranks
from processing.edge_points import DATA_DIR, extract_points, load_image, make_summary, save_results as export_results

# The simulations the Run button offers (processing/aerof.py), from the fastest to the slowest. On the cow mesh (6,058
# nodes) with 16 MPI ranks they took 5, 8 and 11 s natively (pitching runs the steady simulation first).
SIMULATION_CHOICES = (('steady', 'steady (fastest)'), ('unsteady', 'unsteady'), ('pitching', 'pitching (slowest)'))
CPUS_TOOLTIP = ('MPI ranks (NP) for AERO-F; the mesh is split into as many subdomains. At most the CPUs Docker can use '
                '(Docker Desktop: Settings > Resources); more than the physical cores runs slower.')
PRESET_1 = {'points': 100, 'simulation': 'steady', 'cpus': 2}


class EdgePointsApp(QMainWindow):
    """Desktop controls that call the reusable functions in edge_points.py."""

    # Emitted with run_aerof()'s result when a simulation finishes: result['exodus'] is the Exodus file and
    # result['forces'] the force history (see processing/aerof.py). The last result is also kept in self.simulation.
    simulation_finished = Signal(object)

    def __init__(self, count=100, output=None, foreground='auto',
                 threshold=None, min_area=25, include_holes=False, presets_path=None):
        super().__init__()
        if not isinstance(count, int) or isinstance(count, bool) or count < 3:
            raise ValueError('Point count must be an integer of at least 3.')
        self.output = None if output is None else Path(output) # None defaults to data/image_name/
        self.foreground = foreground
        self.threshold = threshold
        self.min_area = min_area
        self.include_holes = include_holes
        self.image_path = None
        self.source_image = None # image loaded by user
        self.image = None # mirror of image if "Flip" is checked
        self.mask = None
        self.boundaries = []
        self.saved_to = None
        self.mesh_path = None # the .top mesh of the points on screen, once meshed
        self.worker = None # the AERO-F run in progress
        self.simulation = None # run_aerof()'s result for the last finished simulation
        self.run_stages = []
        if presets_path is None:
            folder = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)
            presets_path = Path(folder) / '2d-flow-sim' / 'presets.json'
        self.presets_path = Path(presets_path)
        self.saved_presets = {}
        self.preset_load_error = ''
        try:
            self.saved_presets = load_presets(self.presets_path)
        except (OSError, ValueError) as error:
            self.preset_load_error = f'Could not read saved presets: {error}'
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
            QPushButton, QComboBox, QDoubleSpinBox {
                color: #34445a; background: #ffffff; border: 1px solid #d7e0eb;
                border-radius: 7px; padding: 8px 13px; min-height: 18px;
            }
            QPushButton:hover, QComboBox:hover { background: #f5f8ff; border-color: #b7c8e5; }
            QPushButton:pressed { background: #eaf1ff; }
            QPushButton:disabled { color: #9aa6b5; background: #f1f3f6; border-color: #e3e7ed; }
            QDoubleSpinBox:disabled { color: #9aa6b5; background: #f1f3f6; border-color: #e3e7ed; }
            QPushButton[primary="true"] {
                color: #ffffff; background: #2563eb; border-color: #2563eb; font-weight: 600;
            }
            QPushButton[primary="true"]:hover { background: #1d4ed8; border-color: #1d4ed8; }
            QPushButton[primary="true"]:disabled {
                color: #9aa6b5; background: #f1f3f6; border-color: #e3e7ed;
            }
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
            QProgressBar {
                background: #e1e7f0; border: none; border-radius: 4px;
            }
            QProgressBar::chunk { background: #2563eb; border-radius: 4px; }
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
        self.aero_button = QPushButton('Aerodynamics…')
        self.aero_button.setToolTip('Open pressure, velocity, Mach, and lift/drag plots in a separate window')
        self.aero_button.clicked.connect(self.show_aerodynamics)
        heading.addWidget(self.aero_button)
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
        self.run_button = QPushButton('Run simulation')
        self.run_button.setToolTip('Run AERO-F on the mesh in Docker (meshing first if needed); the results go to '
                                   'the aerof/ folder next to the mesh')
        self.run_button.clicked.connect(self.run_simulation)
        self.run_button.setEnabled(False)
        toolbar.addWidget(self.open_button)
        toolbar.addWidget(self.save_button)
        toolbar.addWidget(self.mesh_button)
        toolbar.addWidget(self.run_button)
        self.simulation_box = QComboBox()
        for simulation, label in SIMULATION_CHOICES:
            self.simulation_box.addItem(label, simulation)
        self.simulation_box.setCurrentIndex(self.simulation_box.findData('unsteady'))   # as on the command line
        self.simulation_box.setToolTip(
            'AERO-F simulation to run: steady: the steady state; unsteady: 0.2 s of flow past the fixed body, '
            'from uniform flow; pitching: the steady state, then 0.2 s of pitching by ±10° at 5 Hz')
        toolbar.addWidget(self.simulation_box)
        cpus_label = QLabel('CPUs')
        cpus_label.setObjectName('mutedLabel')
        toolbar.addWidget(cpus_label)
        self.cpus_box = QComboBox()
        self.cpus_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        toolbar.addWidget(self.cpus_box)
        divider = QFrame()
        divider.setObjectName('divider')
        divider.setFrameShape(QFrame.Shape.VLine)
        toolbar.addWidget(divider)
        self.flip = QCheckBox('Flip horizontally')
        self.flip.setToolTip('Mirror the image left-right. The flow runs from left to right, so the trailing edge '
                             'must be the rightmost point.')
        toolbar.addWidget(self.flip)
        toolbar.addStretch()
        layout.addWidget(toolbar_panel)
        self.toolbar_panel = toolbar_panel

        flow_panel = QFrame()
        flow_panel.setObjectName('panel')
        flow_row = QHBoxLayout(flow_panel)
        flow_row.setContentsMargins(14, 10, 14, 10)
        flow_row.setSpacing(12)
        flow_row.addWidget(QLabel('Velocity (m/s)'))
        self.velocity_box = QDoubleSpinBox()
        self.velocity_box.setRange(0.01, 1000.0)
        self.velocity_box.setDecimals(2)
        self.velocity_box.setSingleStep(5.0)
        # Mach 0.2 at the template's pressure and density is approximately 65.63 m/s.
        self.velocity_box.setValue(65.63)
        self.velocity_box.setKeyboardTracking(False)
        self.velocity_box.setAccessibleName('Velocity in metres per second')
        self.velocity_box.setToolTip('Incoming flow speed in metres per second.')
        self.velocity_box.setMinimumWidth(120)
        flow_row.addWidget(self.velocity_box)
        flow_row.addSpacing(12)
        flow_row.addWidget(QLabel('Angle of attack (°)'))
        self.angle_box = QDoubleSpinBox()
        self.angle_box.setRange(-90.0, 90.0)
        self.angle_box.setDecimals(1)
        self.angle_box.setSingleStep(0.5)
        self.angle_box.setValue(5.0)
        self.angle_box.setKeyboardTracking(False)
        self.angle_box.setAccessibleName('Angle of attack in degrees')
        self.angle_box.setToolTip('Incoming flow angle in degrees. Pitching adds motion around this angle.')
        self.angle_box.setMinimumWidth(100)
        flow_row.addWidget(self.angle_box)
        flow_row.addStretch()
        layout.addWidget(flow_panel)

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
        self.slider.setRange(3, max(200, count))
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

        legend = QLabel('Red: boundary points     Blue: trailing edge, the rightmost point (point 0)')
        legend.setObjectName('mutedLabel')
        layout.addWidget(legend)
        self.preview = PreviewWidget()
        self.mesh_preview = MeshWidget()
        self.aero_window = AeroResultsWindow(self)
        self.aero_results = self.aero_window.results
        self.tabs = QTabWidget()
        self.tabs.addTab(self.preview, 'Points')
        self.tabs.addTab(self.mesh_preview, 'Mesh')
        self.preset_tab = QWidget()
        preset_layout = QVBoxLayout(self.preset_tab)
        preset_layout.setContentsMargins(20, 20, 20, 20)
        preset_layout.setSpacing(12)
        preset_title = QLabel('Presets')
        preset_title.setObjectName('sectionTitle')
        preset_layout.addWidget(preset_title)
        self.preset_box = QComboBox()
        self.preset_box.setMinimumWidth(240)
        self.preset_box.setAccessibleName('Saved preset')
        self.preset_box.addItem('Preset 1')
        self.preset_box.addItems(list(self.saved_presets))
        preset_layout.addWidget(self.preset_box, 0, Qt.AlignmentFlag.AlignLeft)
        preset_settings = QFormLayout()
        preset_settings.setVerticalSpacing(10)
        self.preset_labels = {}
        for key, label in (('points', 'Points per outline'), ('simulation', 'Simulation'), ('cpus', 'CPUs'),
                           ('velocity', 'Velocity (m/s)'), ('angle_of_attack', 'Angle of attack (°)')):
            self.preset_labels[key] = QLabel()
            preset_settings.addRow(label, self.preset_labels[key])
        preset_layout.addLayout(preset_settings)
        preset_buttons = QHBoxLayout()
        self.preset_button = QPushButton('Apply preset')
        self.preset_button.setProperty('primary', True)
        self.preset_button.clicked.connect(self.apply_preset)
        preset_buttons.addWidget(self.preset_button)
        self.save_preset_button = QPushButton('Save current settings…')
        self.save_preset_button.clicked.connect(self.save_current_preset)
        preset_buttons.addWidget(self.save_preset_button)
        preset_buttons.addStretch()
        preset_layout.addLayout(preset_buttons)
        self.preset_status = QLabel()
        self.preset_status.setObjectName('mutedLabel')
        self.preset_status.setWordWrap(True)
        self.preset_status.setTextFormat(Qt.TextFormat.PlainText)
        preset_layout.addWidget(self.preset_status)
        preset_layout.addStretch()
        self.tabs.addTab(self.preset_tab, 'Preset')
        layout.addWidget(self.tabs, 1)

        progress_row = QHBoxLayout()
        progress_row.setSpacing(12)
        self.progress_label = QLabel('Ready')
        self.progress_label.setObjectName('mutedLabel')
        self.progress_label.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Preferred)
        progress_row.addWidget(self.progress_label)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(8)
        self.progress_bar.setAccessibleName('Task progress')
        progress_row.addWidget(self.progress_bar, 1)
        layout.addLayout(progress_row)
        self.status = QLabel('Open an image, then move the slider.')
        self.status.setObjectName('statusBar')
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        # Ask Docker how many CPUs it can use, in the background (again whenever the window comes to the front, in
        # case Docker Desktop was started or its settings changed meanwhile).
        self.docker_cpus = None
        self.cpus_query = QProcess(self)
        self.cpus_query.finished.connect(self.docker_cpus_answered)
        self.cpus_query.errorOccurred.connect(self.docker_cpus_failed)
        self.set_docker_cpus(None, 'Asking Docker how many CPUs it can use…')
        self.query_docker_cpus()
        self.show_preset()
        # Wide enough for the whole toolbar (+ the window's side margins); the CPU menu's "auto" is about as wide as "48".
        self.setMinimumWidth(max(820, toolbar_panel.sizeHint().width() + 48))


    def connect_updates(self):
        """Connect control changes to a short preview update timer."""

        # Wait briefly after a slider change so dragging stays responsive.
        self.update_timer = QTimer(self)
        self.update_timer.setSingleShot(True)
        self.update_timer.setInterval(120)
        self.update_timer.timeout.connect(self.update_preview)
        self.slider.valueChanged.connect(self.schedule_update)
        self.flip.toggled.connect(self.flip_image)
        self.slider.valueChanged.connect(self.update_preset_state)
        self.simulation_box.currentIndexChanged.connect(self.update_preset_state)
        self.cpus_box.currentIndexChanged.connect(self.update_preset_state)
        self.velocity_box.valueChanged.connect(self.update_preset_state)
        self.angle_box.valueChanged.connect(self.update_preset_state)
        self.preset_box.currentIndexChanged.connect(self.show_preset)

    def selected_preset(self):
        if self.preset_box.currentText() == 'Preset 1':
            return PRESET_1
        return self.saved_presets[self.preset_box.currentText()]

    def show_preset(self, index=None):
        preset = self.selected_preset()
        for key, label in self.preset_labels.items():
            value = preset.get(key, 'Keep current')
            if key == 'simulation':
                value = value.capitalize()
            label.setText(str(value))
        self.update_preset_state()

    def save_current_preset(self):
        """Save the five current controls under a name chosen by the user."""
        if self.worker is not None or self.cpus_box.currentData() is None or self.preset_load_error:
            return
        name, accepted = QInputDialog.getText(self, 'Save preset', 'Preset name:')
        if not accepted:
            return
        name = name.strip()
        if not name or name.casefold() == 'preset 1':
            QMessageBox.warning(self, 'Choose a name', 'Enter a name other than Preset 1.')
            return
        try:
            # Read again so presets saved in another app window are kept too.
            presets = load_presets(self.presets_path)
            if name in presets:
                answer = QMessageBox.question(
                    self, 'Replace preset?', f'Replace the saved settings for "{name}"?',
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No)
                if answer != QMessageBox.StandardButton.Yes:
                    return
            presets[name] = {'points': self.slider.value(), 'simulation': self.simulation_box.currentData(),
                             'cpus': self.cpus_box.currentData(), 'velocity': self.velocity_box.value(),
                             'angle_of_attack': self.angle_box.value()}
            save_presets(self.presets_path, presets)
        except (OSError, ValueError) as error:
            QMessageBox.critical(self, 'Could not save preset', str(error))
            return
        self.saved_presets = presets
        self.preset_box.blockSignals(True)
        self.preset_box.clear()
        self.preset_box.addItem('Preset 1')
        self.preset_box.addItems(list(presets))
        self.preset_box.setCurrentText(name)
        self.preset_box.blockSignals(False)
        self.show_preset()
        self.preset_status.setText(f'Saved "{name}".')
        self.status.setText(f'Saved preset "{name}".')

    def apply_preset(self):
        """Apply the selected settings without starting a simulation."""
        preset = self.selected_preset()
        name = self.preset_box.currentText()
        if self.worker is not None or self.docker_cpus is None or self.docker_cpus < preset['cpus']:
            self.update_preset_state()
            return
        points_changed = self.slider.value() != preset['points']
        self.slider.setMaximum(max(self.slider.maximum(), preset['points']))
        self.slider.setValue(preset['points'])
        self.simulation_box.setCurrentIndex(self.simulation_box.findData(preset['simulation']))
        self.cpus_box.setCurrentIndex(self.cpus_box.findData(preset['cpus']))
        if 'velocity' in preset:
            self.velocity_box.setValue(preset['velocity'])
        if 'angle_of_attack' in preset:
            self.angle_box.setValue(preset['angle_of_attack'])
        if self.image is not None and (points_changed or self.update_timer.isActive()):
            self.update_preview()
        self.preset_status.setText(f'{name} applied.')
        self.status.setText(f'{name} applied: {self.slider.value()} points per outline, '
                            f'{self.simulation_box.currentData()}, {self.cpus_box.currentData()} CPUs, '
                            f'{self.velocity_box.value():g} m/s, {self.angle_box.value():g}°.')

    def update_preset_state(self, value=None):
        preset = self.selected_preset()
        name = self.preset_box.currentText()
        available = self.worker is None and self.docker_cpus is not None and self.docker_cpus >= preset['cpus']
        self.preset_button.setEnabled(available)
        self.preset_box.setEnabled(self.worker is None)
        self.save_preset_button.setEnabled(
            self.worker is None and self.cpus_box.currentData() is not None and not self.preset_load_error)
        if self.worker is not None:
            message = 'Available after the simulation finishes.'
        elif self.docker_cpus is None:
            message = ('Checking Docker…' if self.cpus_query.state() != QProcess.ProcessState.NotRunning
                       else 'Start Docker Desktop to use this preset.')
        elif self.preset_load_error:
            message = self.preset_load_error
        elif self.docker_cpus < preset['cpus']:
            message = f'This preset needs {preset["cpus"]} CPUs. Docker has {self.docker_cpus} available.'
        elif (self.slider.value() == preset['points'] and self.simulation_box.currentData() == preset['simulation']
              and self.cpus_box.currentData() == preset['cpus']
              and self.velocity_box.value() == preset.get('velocity', self.velocity_box.value())
              and self.angle_box.value() == preset.get('angle_of_attack', self.angle_box.value())):
            message = f'Current settings match {name}.'
        else:
            message = 'Ready to apply.'
        self.preset_status.setText(message)

    def set_task_progress(self, label, complete=False, busy=False):
        """Show an unmeasured task or its result without inventing a percentage."""
        self.progress_bar.setRange(0, 0 if busy else 1)
        self.progress_bar.setValue(int(complete))
        self.progress_label.setText(label)

    def show_run_stage(self, stage, label=None):
        """The bar counts finished stages, not elapsed time or solver convergence."""
        self.progress_bar.setRange(0, len(self.run_stages))
        self.progress_bar.setValue(stage)
        self.progress_label.setText(
            f'Step {stage + 1} of {len(self.run_stages)} · {label or self.run_stages[stage][1]}')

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
        self.mesh_path = None # the points are changing
        self.save_button.setEnabled(False)
        self.mesh_button.setEnabled(False)
        self.run_button.setEnabled(False)
        self.status.setText('Updating preview…')
        self.set_task_progress('Updating points…', busy=True)
        self.update_timer.start()

    def update_preview(self):
        self.update_timer.stop()
        if self.image is None:
            return
        try:
            self.mask, self.boundaries = extract_points(
                self.image, count=self.slider.value(),
                foreground=self.foreground, threshold=self.threshold,
                min_area=self.min_area, include_holes=self.include_holes)
            if not self.boundaries:
                raise ValueError('No outlines found. Choose a clear silhouette on a plain background.')
        except (ValueError, cv2.error) as error:
            self.boundaries = []
            self.mesh_path = None
            self.save_button.setEnabled(False)
            self.mesh_button.setEnabled(False)
            self.run_button.setEnabled(False)
            self.status.setText(str(error))
            self.set_task_progress('No valid outline')
            self.preview.set_result(self.image, [])
            return
        self.count_label.setText(str(self.slider.value()))
        self.save_button.setEnabled(True)
        self.mesh_button.setEnabled(True)
        self.run_button.setEnabled(True)
        self.saved_to = None   # results on screen have not been saved yet
        self.mesh_path = None  # nor meshed
        total = 0
        for boundary in self.boundaries:
            total += len(boundary['points'])
        self.status.setText(f'{self.slider.value()} points per outline · '
                            f'{len(self.boundaries)} outline(s) · {total} points total')
        self.preview.set_result(self.image, self.boundaries)
        self.set_task_progress('Ready to mesh')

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
        summary = make_summary(self.image_path, self.image, self.boundaries)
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
        self.set_task_progress('Creating mesh…', busy=True)
        QApplication.processEvents()
        mesh_path = self.saved_to / f'{self.image_path.stem}.top'
        try:
            nodes, tets, triangles, body = mesh(self.boundaries[0]['points'], mesh_path)
        except Exception as error:
            QMessageBox.critical(self, 'Could not mesh', str(error))
            self.status.setText('Meshing failed.')
            self.set_task_progress('Meshing failed')
            return
        self.mesh_path = mesh_path
        self.mesh_preview.setMesh(nodes, triangles, body)
        self.tabs.setCurrentWidget(self.mesh_preview)
        self.status.setText(f"Mesh with {len(nodes)} nodes and {len(tets)} tetrahedra "
                            f"saved to {mesh_path}")
        self.set_task_progress('Mesh ready', complete=True)

    def run_simulation(self):
        """Run AERO-F on the current mesh (meshing first if needed) in the background; while it runs, the button
        stops it. The project goes to the aerof/ folder next to the mesh, as with the --aerof command-line option."""
        if self.worker is not None:
            self.stop_simulation()
            return
        if self.mesh_path is None:
            self.mesh_results()
            if self.mesh_path is None:
                return
        self.worker = AerofWorker(self.mesh_path, self.mesh_path.parent / 'aerof',
                                  simulation=self.simulation_box.currentData(),
                                  ranks=self.cpus_box.currentData(),   # None: AERO-F's default for Docker's CPUs
                                  velocity=self.velocity_box.value(),
                                  angle_of_attack=self.angle_box.value(),
                                  parent=self)
        self.worker.message.connect(self.show_progress)
        self.worker.succeeded.connect(self.simulation_succeeded)
        self.worker.failed.connect(self.simulation_failed)
        self.worker.finished.connect(self.simulation_ended)
        simulations = ('steady', 'pitching') if self.worker.simulation == 'pitching' else (self.worker.simulation,)
        self.run_stages = [('Downloading the AERO-F image', 'Checking Docker'),
                           ('Preprocessing ', 'Preparing simulation')]
        for simulation in simulations:
            self.run_stages.extend([
                (f'Running AERO-F: {simulation}', f'Running {simulation} simulation'),
                (f'Post-processing {simulation}', f'Saving {simulation} results'),
            ])
        self.set_running(True)
        self.status.setText('Starting AERO-F (checking Docker)…')
        self.show_run_stage(0)
        self.worker.start()

    def stop_simulation(self):
        if self.worker is not None:
            self.status.setText('Stopping AERO-F…')
            self.progress_label.setText('Stopping simulation…')
            self.run_button.setEnabled(False)
            self.worker.stop()

    def set_running(self, running):
        """While AERO-F runs, keep the points and the mesh as they are, and turn the run button into Stop."""
        for widget in (self.open_button, self.slider, self.flip, self.simulation_box, self.cpus_box,
                       self.velocity_box, self.angle_box):
            widget.setEnabled(not running)
        for button in (self.save_button, self.mesh_button):
            button.setEnabled(not running and bool(self.boundaries))
        self.run_button.setText('Stop' if running else 'Run simulation')
        self.run_button.setEnabled(running or bool(self.boundaries))
        self.update_preset_state()

    def show_progress(self, text):
        if self.worker is None or self.worker.stop_requested:
            return
        message = text.removeprefix('== ')
        self.status.setText(message)
        for stage, (prefix, label) in enumerate(self.run_stages):
            if message.startswith(prefix):
                self.show_run_stage(stage, 'Downloading solver image' if stage == 0 else label)
                break

    def show_aerodynamics(self):
        """Open the results window, reusing its data and bringing it to the front."""
        if self.aero_window.isMinimized():
            self.aero_window.showNormal()
        else:
            self.aero_window.show()
        self.aero_window.raise_()
        self.aero_window.activateWindow()

    def simulation_succeeded(self, result):
        self.simulation = result
        self.show_aerodynamics()
        self.aero_results.load_run(result)
        self.status.setText(f"AERO-F {result['simulation']} finished ({result['ranks']} MPI ranks). "
                            f"Exodus file: {result['exodus']}")
        self.progress_bar.setValue(self.progress_bar.maximum())
        self.progress_label.setText('Complete · Results ready')
        self.simulation_finished.emit(result)

    def simulation_failed(self, message):
        if not message:
            self.status.setText('AERO-F stopped.')
            self.progress_label.setText('Stopped')
            return
        self.status.setText('AERO-F failed.')
        self.progress_label.setText('Simulation failed')
        QMessageBox.critical(self, 'AERO-F failed', message)

    def simulation_ended(self):
        self.worker.deleteLater()
        self.worker = None
        self.set_running(False)

    def query_docker_cpus(self):
        """Ask Docker, in the background, how many CPUs its containers can use (see docker_cpus_answered)."""
        if self.cpus_query.state() == QProcess.ProcessState.NotRunning:
            self.cpus_query.start('docker', ['info', '--format', '{{.NCPU}}'])
            self.update_preset_state()

    def docker_cpus_answered(self, exit_code, exit_status=None):
        output = bytes(self.cpus_query.readAllStandardOutput()).decode(errors='replace').strip()
        if exit_code == 0 and output.isdigit() and int(output) > 0:
            self.set_docker_cpus(int(output))
        else:
            self.set_docker_cpus(None, 'Docker is not running: start Docker Desktop to choose.')

    def docker_cpus_failed(self, error):
        if error == QProcess.ProcessError.FailedToStart:   # no docker command
            self.set_docker_cpus(None, 'Docker is not installed.')

    def set_docker_cpus(self, cpus, reason=''):
        """Offer 1 to cpus MPI ranks, keeping the current choice if it still fits.

        cpus None (unknown, because of reason) offers only "auto": the run then uses all the CPUs Docker can use, up
        to 16.
        """
        if cpus is not None and cpus == self.docker_cpus and self.cpus_box.count() == cpus:
            return
        chosen = self.cpus_box.currentData()
        self.docker_cpus = cpus
        self.cpus_box.clear()
        if cpus is None:
            self.cpus_box.addItem('auto', None)
            self.cpus_box.setToolTip(f'{reason}\n"auto" uses all the CPUs Docker can use, up to 16.\n{CPUS_TOOLTIP}')
        else:
            self.cpus_box.setToolTip(f'Docker can use {cpus} CPUs.\n{CPUS_TOOLTIP}')
            for ranks in range(1, cpus + 1):
                self.cpus_box.addItem(str(ranks), ranks)
            if not (isinstance(chosen, int) and 1 <= chosen <= cpus):
                chosen = choose_ranks(cpus)   # all of them, up to 16
            self.cpus_box.setCurrentIndex(chosen - 1)
        self.cpus_box.setEnabled(self.worker is None)
        self.update_preset_state()

    def changeEvent(self, event):
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow() and self.worker is None:
            self.query_docker_cpus()
        super().changeEvent(event)

    def closeEvent(self, event):
        if self.worker is not None:
            answer = QMessageBox.question(
                self, 'Stop the simulation?', 'AERO-F is still running. Stop it and close?',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.worker.stop()
            self.worker.wait()
        self.update_timer.stop()
        if self.cpus_query.state() != QProcess.ProcessState.NotRunning:
            self.cpus_query.kill()
            self.cpus_query.waitForFinished(1000)
        self.aero_window.close()
        super().closeEvent(event)


def launch_gui(count=100, output=None, foreground='auto', threshold=None,
               min_area=25, include_holes=False):
    """Open the slider interface. Importing the module does not open a window."""
    application = QApplication.instance()
    owns_application = application is None
    if owns_application:
        application = QApplication(sys.argv[:1])
    application.setApplicationName('2D Flow Studio')
    window = EdgePointsApp(
        count=count, output=output, foreground=foreground, threshold=threshold,
        min_area=min_area, include_holes=include_holes)
    window.show()
    if owns_application:
        return application.exec()
    return window


if __name__ == '__main__':
    launch_gui()
