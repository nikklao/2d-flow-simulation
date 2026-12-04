"""Run AERO-F from the GUI without blocking the window: run_aerof() in a worker thread."""
from PySide6.QtCore import QThread, Signal

from processing.aerof import AerofCancelled, AerofRunner, run_aerof

# import traceback

class AerofWorker(QThread):
    """Runs processing.aerof.run_aerof() in its own thread; stop() ends it early.

    Connect to the signals before start(). They arrive in the window's thread, so slots may update widgets.
    """
    message = Signal(str)          # a progress line from run_aerof(), e.g. "== Running AERO-F: steady, ..."
    succeeded = Signal(object)     # run_aerof()'s result: the paths of the Exodus file, the forces, ...
    failed = Signal(str)           # what went wrong; an empty string when the run was stopped

    def __init__(self, mesh_path, project, simulation='pitching', ranks=None, parent=None,
                 velocity=None, angle_of_attack=None):
        super().__init__(parent)
        self.mesh_path = mesh_path
        self.project = project
        self.simulation = simulation
        self.ranks = ranks
        self.velocity = velocity
        self.angle_of_attack = angle_of_attack
        self.runner = None
        self.stop_requested = False

    def run(self):
        try:
            # Checks Docker, and downloads the AERO-F image the first time (about 275 MB).
            self.runner = AerofRunner(echo=self.message.emit)
            if self.stop_requested:          # stop() came while Docker was being checked
                self.runner.cancel()
            result = run_aerof(self.mesh_path, self.project, self.simulation, ranks=self.ranks,
                               echo=self.message.emit, runner=self.runner,
                               velocity=self.velocity, angle_of_attack=self.angle_of_attack)
        except AerofCancelled:
            self.failed.emit('')
        except Exception as error:           # report every error in the window, not only in the terminal
            # traceback.print_exc()
            self.failed.emit(str(error) or type(error).__name__)
        else:
            self.succeeded.emit(result)

    def stop(self):
        """Stop the running step (the container is killed) and do not start the next one."""
        self.stop_requested = True
        if self.runner is not None:
            self.runner.cancel()
