"""Run AERO-F on a mesh from mesh(): set up a case, preprocess, solve, and merge the results into an Exodus file.

AERO-F runs in the container image that GitHub builds from docker/Dockerfile (see the README). Each step is one of the
case scripts in aerof/, run with `docker run`; the project folder is mounted at /work so the scripts find their files.

Three simulations, one deck each (aerof/FluidFile.<simulation>, from the FRG short course):
    steady     steady state (Case1), run to convergence
    unsteady   time-accurate flow past the fixed body, from uniform flow
    pitching   forced pitching about the quarter chord (Case3), starting from the steady solution, so
               run_aerof() runs the steady simulation first

Project layout (the FRG convention, as in a hand-run AERO-F project; one project per mesh, one folder per case, and
in it one set of files per simulation):

    <project>/prepro.sh                         partnmesh + sower: split the mesh into one subdomain per MPI rank
    <project>/sources/mesh.top                  copy of the mesh
    <project>/data/fluidmodel.*                 the split mesh (data/decomposition: which split it is)
    <project>/simulations/<case>/FluidFile.<simulation>     the decks; edit them to tune the case, then run again
    <project>/simulations/<case>/run.<simulation>.sh        the solver (log.<simulation>.out, results.<simulation>/,
                                                            references.<simulation>/)
    <project>/simulations/<case>/postpro.<simulation>.sh    sower merge + xp2exo -> postpro.<simulation>/
    <project>/simulations/<case>/clean.<simulation>.sh      removes a simulation's outputs

Example (from the repository root):
    from processing.aerof import run_aerof
    run = run_aerof('data/cow1/cow1.top', 'data/cow1/aerof', 'pitching')   # runs steady, then pitching
    run['exodus'], run['forces']        # postpro.pitching/cow1.pitching.exo, results.pitching/LiftandDrag.out
    run['runs']['steady']['exodus']     # the steady run's outputs
Or from a terminal:  python -m processing.aerof data/cow1/cow1.top --simulation steady
"""
import argparse
import os
from pathlib import Path, PurePosixPath
import shutil
import signal
from string import Template
import subprocess
import sys
import threading
import uuid

import numpy as np

IMAGE = os.environ.get('AEROF_IMAGE', 'ghcr.io/nikklao/2d-flow-simulation/aero-f:latest')
TEMPLATES = Path(__file__).resolve().parents[1] / 'aerof'   # the case scripts and the deck templates
SIMULATIONS = ('steady', 'unsteady', 'pitching')            # one deck each: aerof/FluidFile.<simulation>
# Simulations whose deck starts from another simulation's final solution (Input.Solution = "references.<other>/...");
# run_aerof() runs that other simulation first.
STARTS_FROM = {'pitching': 'steady'}
# Default MPI rank count: every CPU Docker can use, up to this many. Docker counts hyperthreads as CPUs, and ranks
# beyond the physical cores slow a run down. Steady run on the cow mesh (6,058 nodes) on a 24-core, 48-thread
# workstation: 16 ranks 4.8 s, 24 ranks 4.1 s, 48 ranks 6.6 s.
MAX_DEFAULT_RANKS = 16
SHM_SIZE = '4g'                                             # shared memory for MPI inside the container
# Preprocessing takes seconds. sower has hung while grouping subdomains for a rank map (on a mesh with nodes that no
# element uses; check_mesh() now refuses those), so as a safeguard it gets a time limit.
PREPRO_TIMEOUT = 300


class AerofError(RuntimeError):
    """Docker or an AERO-F step failed; the message says what to do."""


class AerofTimeout(AerofError):
    """An AERO-F step took longer than its time limit and was stopped."""


class AerofCancelled(AerofError):
    """The run was stopped with AerofRunner.cancel() (e.g. the GUI's Stop button)."""


def read_wall_nodes(top_path):
    """Return the (x, y) coordinates of the body's surface nodes in a .top mesh (the StickMoving element set)."""
    coordinates = {}
    wall_nodes = set()
    section = None
    with open(top_path) as file:
        for line in file:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == 'Nodes':
                section = 'nodes'
            elif parts[0] == 'Elements':
                section = 'wall' if parts[1].startswith('StickMoving') else 'other'
            elif section == 'nodes':
                coordinates[int(parts[0])] = (float(parts[1]), float(parts[2]))
            elif section == 'wall':
                wall_nodes.update(int(node) for node in parts[2:])   # element id, type, then node ids
    if not wall_nodes:
        raise ValueError(f'{top_path} has no StickMoving (body surface) elements.')
    return np.array([coordinates[node] for node in sorted(wall_nodes)])


def check_mesh(top_path):
    """Raise ValueError if the .top mesh has nodes that no element uses: sower hangs or crashes on them.

    Meshes written by processing/mesh.py before 2026-11-30 have two (the far-field arcs' centre points).
    """
    node_count = 0
    used = set()
    section = None
    with open(top_path) as file:
        for line in file:
            parts = line.split()
            if not parts:
                continue
            if parts[0] in ('Nodes', 'Elements'):
                section = parts[0]
            elif section == 'Nodes':
                node_count += 1
            else:
                used.update(parts[2:])   # element id, type, then node ids
    unused = node_count - len(used)
    if unused > 0:
        raise ValueError(f'{top_path} has {unused} node(s) that no element uses, which make sower fail. '
                         'Mesh the outline again (processing/mesh.py now leaves them out).')


def quarter_chord(top_path):
    """Return the body's quarter-chord point (x, y): a quarter of the way from the leading to the trailing edge.

    The flow runs in +x, so the leading edge is the body's smallest x and the trailing edge its largest x. For a mesh
    from mesh() with the trailing edge on the right, the body spans x in [-1, 0], so the quarter chord is near x = -0.75.
    """
    points = read_wall_nodes(top_path)
    x = points[:, 0]
    leading_edge = points[np.isclose(x, x.min())].mean(axis=0)
    trailing_edge = points[np.isclose(x, x.max())].mean(axis=0)
    return leading_edge + 0.25 * (trailing_edge - leading_edge)


def setup_case(mesh_path, project, case=None, overwrite_decks=False):
    """Create (or update) an AERO-F project for this mesh and return the case folder (default name: the mesh's name).

    The mesh and the scripts are always copied; the case gets run.<simulation>.sh, postpro.<simulation>.sh and
    clean.<simulation>.sh for every simulation. Each deck (FluidFile.<simulation>) is written from its template in
    aerof/ only if the case does not have it yet, so changes made while tuning the case are kept; overwrite_decks=True
    replaces them.
    """
    check_mesh(mesh_path)
    project = Path(project)
    case = case or Path(mesh_path).stem
    case_dir = project / 'simulations' / case
    (project / 'sources').mkdir(parents=True, exist_ok=True)
    case_dir.mkdir(parents=True, exist_ok=True)
    mesh_copy = project / 'sources' / 'mesh.top'
    if Path(mesh_path).resolve() != mesh_copy.resolve():
        shutil.copyfile(mesh_path, mesh_copy)
    shutil.copyfile(TEMPLATES / 'prepro.sh', project / 'prepro.sh')
    x, y = quarter_chord(mesh_copy)
    values = {'CASE': case, 'MESH': Path(mesh_path).name, 'PITCH_X': f'{x:.6f}', 'PITCH_Y': f'{y:.6f}'}
    for simulation in SIMULATIONS:
        for script in ('run', 'postpro', 'clean'):   # one script each, which finds its deck from its own name
            shutil.copyfile(TEMPLATES / f'{script}.sh', case_dir / f'{script}.{simulation}.sh')
        deck = case_dir / f'FluidFile.{simulation}'
        if overwrite_decks or not deck.exists():
            text = Template((TEMPLATES / f'FluidFile.{simulation}').read_text()).substitute(values)
            deck.write_text(text, newline='\n')   # AERO-F and bash want Unix line endings, also on Windows
    return case_dir


def outputs(case_dir, simulation):
    """Paths of one simulation's main outputs in a case folder: log, force history, Exodus file, restart folder."""
    case_dir = Path(case_dir)
    return {'log': case_dir / f'log.{simulation}.out',
            'forces': case_dir / f'results.{simulation}' / 'LiftandDrag.out',
            'exodus': case_dir / f'postpro.{simulation}' / f'{case_dir.name}.{simulation}.exo',
            'references': case_dir / f'references.{simulation}'}


def set_inlet_conditions(case_dir, simulations, velocity=None, angle_of_attack=None):
    """Update only the inlet settings chosen in the GUI; keep other case edits."""
    for simulation in simulations:
        deck = case_dir / f'FluidFile.{simulation}'
        lines = []
        in_inlet = False
        found_inlet = False
        for line in deck.read_text().splitlines(keepends=True):
            if line.strip() == 'under Inlet {':
                in_inlet = True
                found_inlet = True
            elif in_inlet and line.strip() == '}':
                if velocity is not None:
                    lines.append(f'    Velocity = {velocity};\n')
                if angle_of_attack is not None:
                    # Beta turns the flow in this mesh's x-y plane; Alpha points out of the plane.
                    lines.append(f'    Alpha = 0.0;\n    Beta = {angle_of_attack};\n')
                in_inlet = False
            if in_inlet:
                name = line.split('=', 1)[0].strip()
                # Mach takes priority over Velocity in AERO-F, so remove it when using m/s.
                if velocity is not None and name in ('Mach', 'Velocity'):
                    continue
                if angle_of_attack is not None and name in ('Alpha', 'Beta'):
                    continue
            lines.append(line)
        if not found_inlet:
            raise ValueError(f'No Inlet block found in {deck}.')
        deck.write_text(''.join(lines), newline='\n')


def steady_convergence(case_dir):
    """Return (iterations, relative residual) at the end of the steady run, from results.steady/Residual.out."""
    rows = [line.split() for line in (Path(case_dir) / 'results.steady' / 'Residual.out').read_text().splitlines()
            if line.strip() and not line.startswith('#')]
    return int(rows[-1][0]), float(rows[-1][2])


def choose_ranks(cpus):
    """Return the default number of MPI ranks for this many CPUs: all of them, up to MAX_DEFAULT_RANKS."""
    return max(1, min(cpus, MAX_DEFAULT_RANKS))


def docker_command(project, workdir, script, env=None, image=IMAGE, user=None, name=None):
    """Return the `docker run` command (a list) that runs `bash script` in project/workdir inside the container.

    The project folder is mounted at /work. env holds variables for the script (e.g. {'NPF': 4}); user is "uid:gid"
    on Linux with Docker Engine, so the files written into the project belong to you; name lets a caller stop it.
    """
    workdir = PurePosixPath('/work', Path(workdir).as_posix())
    command = ['docker', 'run', '--rm', '--platform', 'linux/amd64', f'--shm-size={SHM_SIZE}',
               '-v', f'{Path(project).resolve()}:/work', '-w', str(workdir)]
    if name is not None:
        command += ['--name', name]
    if user is not None:
        command += ['--user', user]
    for key, value in (env or {}).items():
        command += ['-e', f'{key}={value}']
    return command + [image, 'bash', script]


def check_docker(image=IMAGE, pull=True, echo=print):
    """Check that Docker runs and has the AERO-F image, downloading the image if needed (about 275 MB, once).

    Returns {'cpus': CPUs available to containers, 'desktop': True for Docker Desktop}. Raises AerofError otherwise.
    """
    if shutil.which('docker') is None:
        raise AerofError('Docker is not installed. Install Docker Desktop (https://docs.docker.com/get-docker/), '
                         'start it, and try again.')
    info = subprocess.run(['docker', 'info', '--format', '{{.NCPU}};{{.OperatingSystem}}'],
                          capture_output=True, text=True)
    if info.returncode != 0:
        if 'permission denied' in info.stderr.lower():
            hint = ('Your user may not use Docker. On Linux, add it to the "docker" group '
                    '(sudo usermod -aG docker $USER) and log in again.')
        else:
            hint = 'Docker is installed but not running: start Docker Desktop and try again.'
        raise AerofError(f'{hint}\n{info.stderr.strip()}')
    cpus, system = info.stdout.strip().split(';', 1)
    if subprocess.run(['docker', 'image', 'inspect', image], capture_output=True).returncode != 0:
        if not pull:
            raise AerofError(f'The AERO-F image {image} is not downloaded yet.')
        echo(f'== Downloading the AERO-F image {image} (about 275 MB, once)')
        if subprocess.run(['docker', 'pull', '--platform', 'linux/amd64', image]).returncode != 0:
            raise AerofError('Could not download the AERO-F image. If the repository is private, log in first:\n'
                             '  docker login ghcr.io   (user: your GitHub name; password: a token with read:packages)')
    return {'cpus': int(cpus), 'desktop': 'Docker Desktop' in system}


class AerofRunner:
    """Runs the case scripts in the AERO-F container, or with an AERO-F build on this computer (native=True).

    Creating a runner checks Docker and downloads the image if needed. The native mode is for computers with the
    Farhat Research Group's own build (~/frg/aero_env.sh), e.g. a lab workstation or cluster.
    """

    def __init__(self, native=False, image=IMAGE, pull=True, echo=print):
        self.native = native
        self.image = image
        self.echo = echo
        self.cancelled = False
        self.current = None              # (process, container name) of the running script, for cancel()
        self.lock = threading.Lock()
        if native:
            if not (Path.home() / 'frg' / 'aero_env.sh').is_file():
                raise AerofError('native=True needs an AERO-F build with ~/frg/aero_env.sh; use Docker instead.')
            self.cpus = os.cpu_count() or 1
            self.user = None
        else:
            docker = check_docker(image, pull, echo)
            self.cpus = docker['cpus']
            # Docker Engine on Linux keeps file ownership as is: run as your own user ID (as scripts/aerof.sh does).
            if sys.platform.startswith('linux') and not docker['desktop']:
                self.user = f'{os.getuid()}:{os.getgid()}'
            else:
                self.user = None

    def command(self, project, workdir, script, env=None, name=None):
        """The command that runs `bash script` in project/workdir (for subprocess, or QProcess in the GUI)."""
        if self.native:
            return ['bash', str(Path(project, workdir, script))]
        return docker_command(project, workdir, script, env, self.image, self.user, name)

    def run(self, project, workdir, script, env=None, timeout=None):
        """Run one script and wait for it; its output goes to this terminal.

        Raises AerofError if it fails or takes longer than timeout seconds. On Ctrl+C or a timeout, the container (or,
        natively, the script with everything it started) is stopped, so no solver keeps running in the background.
        """
        env = {key: str(value) for key, value in (env or {}).items()}
        name = f'aerof-{uuid.uuid4().hex[:8]}'
        command = self.command(project, workdir, script, env, name)
        sys.stdout.flush()   # print our messages before the script's output, also when output goes to a file
        with self.lock:
            if self.cancelled:
                raise AerofCancelled('The AERO-F run was stopped.')
            if self.native:
                # Own process group, so stop() can end the script together with mpirun or sower.
                process = subprocess.Popen(command, env={**os.environ, **env}, start_new_session=True)
            else:
                process = subprocess.Popen(command)
            self.current = (process, name)
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.stop(process, name)
            raise AerofTimeout(f'{script} did not finish within {timeout} s in {Path(project, workdir)}.') from None
        except KeyboardInterrupt:
            self.stop(process, name)
            raise
        finally:
            with self.lock:
                self.current = None
        if self.cancelled:
            raise AerofCancelled('The AERO-F run was stopped.')
        if returncode == 125 and not self.native:   # docker run's code for "could not start the container"
            raise AerofError(f'Docker could not start the container for {script} (its message is above). If it says '
                             'the path is not shared, move the project into a folder Docker Desktop shares, or add '
                             'the folder in Docker Desktop: Settings > Resources > File sharing.')
        if returncode != 0:
            raise AerofError(f'{script} failed (exit code {returncode}) in {Path(project, workdir)}.')

    def stop(self, process, name):
        """Stop a running script: the container by name (stopping the docker client alone leaves it running)."""
        if self.native:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:   # it had just finished
                pass
        else:
            subprocess.run(['docker', 'kill', name], capture_output=True)
            process.kill()
        process.wait()

    def cancel(self):
        """Stop the running script and do not start any more; run() then raises AerofCancelled.

        Safe to call from another thread, e.g. a GUI's while run_aerof() runs in a worker thread.
        """
        with self.lock:
            self.cancelled = True
            current = self.current
        if current is not None:
            self.stop(*current)


def run_aerof(mesh_path, project, simulation='pitching', case=None, ranks=None, native=False, image=IMAGE,
              echo=print, runner=None, velocity=None, angle_of_attack=None):
    """Set up the case for this mesh, preprocess, run one simulation and post-process it; return the output paths.

    simulation is 'steady', 'unsteady' or 'pitching'. A simulation that starts from another one's solution (pitching
    starts from steady, see STARTS_FROM) runs that one first. case is the case folder (default: the mesh's name).
    ranks is the number of MPI ranks, and the mesh is split into as many subdomains (one per rank). By default it is the
    number of CPUs Docker can use, up to MAX_DEFAULT_RANKS. Results differ slightly between rank counts (on the cow
    mesh, by up to 0.003% in the steady forces and 0.03% of the peak pitching lift), so compare runs with the same
    count.
    runner is an AerofRunner to use instead of a new one (native and image are then ignored); keep it to be able to
    stop the run from another thread with runner.cancel().
    velocity is the inlet speed in m/s; angle_of_attack is in degrees in the mesh's x-y plane. When omitted,
    existing case settings are kept. For pitching, both the steady and pitching decks use the chosen settings.
    Returns {'case': case folder, 'simulation', 'ranks', 'exodus', 'forces', 'log', 'references': this simulation's
    outputs, 'runs': {simulation: outputs} for every simulation run}.
    """
    if simulation not in SIMULATIONS:
        raise ValueError(f'simulation must be one of {SIMULATIONS}.')
    if ranks is not None and (isinstance(ranks, bool) or not isinstance(ranks, int) or ranks < 1):
        raise ValueError(f'ranks must be a whole number, at least 1 (got {ranks!r}).')
    if velocity is not None and (not np.isfinite(velocity) or velocity <= 0):
        raise ValueError('Velocity must be a positive number in m/s.')
    if angle_of_attack is not None and (not np.isfinite(angle_of_attack) or not -90 <= angle_of_attack <= 90):
        raise ValueError('Angle of attack must be between -90 and 90 degrees.')
    if runner is None:
        runner = AerofRunner(native=native, image=image, echo=echo)
    native = runner.native
    if ranks is None:
        ranks = choose_ranks(runner.cpus)
    elif ranks > runner.cpus:
        where = 'this computer has' if native else 'Docker can use'
        raise ValueError(f'{ranks} MPI ranks is more than the {runner.cpus} CPUs {where}; use fewer'
                         + ('.' if native else ', or give Docker more in Docker Desktop: Settings > Resources.'))
    project = Path(project)
    case_dir = setup_case(mesh_path, project, case)
    workdir = case_dir.relative_to(project)
    chain = [STARTS_FROM[simulation], simulation] if simulation in STARTS_FROM else [simulation]
    if velocity is not None or angle_of_attack is not None:
        set_inlet_conditions(case_dir, chain, velocity, angle_of_attack)
    # prepro.sh splits the mesh into NPF subdomains, one per rank. It runs before every solve (it takes a second), so
    # the steady run and the pitching run that starts from it always use the same split.
    env = {'NPF': ranks}

    echo(f'== Preprocessing {project / "sources" / "mesh.top"} into {ranks} subdomain(s), one per MPI rank '
         '(partnmesh, sower)')
    try:
        runner.run(project, '.', 'prepro.sh', env, timeout=PREPRO_TIMEOUT)
    except AerofTimeout as error:
        raise AerofTimeout(f'{error}\nsower may have hung while splitting the mesh for {ranks} rank(s); '
                           'try another rank count.') from None
    runs = {}
    for current in chain:
        paths = outputs(case_dir, current)
        # Remove the previous run's outputs first (what clean.<simulation>.sh removes), so a failed run cannot leave
        # old files that look like new ones, and postpro does not merge fields the deck no longer writes.
        paths['log'].unlink(missing_ok=True)
        for folder in ('results', 'references', 'postpro'):
            if (case_dir / f'{folder}.{current}').exists():
                shutil.rmtree(case_dir / f'{folder}.{current}')
        start = f', from the {STARTS_FROM[current]} solution' if current in STARTS_FROM else ''
        echo(f'== Running AERO-F: {current}{start}, {ranks} MPI rank(s), in {case_dir}')
        runner.run(project, workdir, f'run.{current}.sh', env)
        if not paths['forces'].is_file():
            raise AerofError(f'AERO-F wrote no results; see {paths["log"]}.')
        if current == 'steady':
            iterations, residual = steady_convergence(case_dir)
            echo(f'== Steady state: relative residual {residual:.1e} after {iterations} iterations')
        echo(f'== Post-processing {current} (sower merge, xp2exo)')
        runner.run(project, workdir, f'postpro.{current}.sh', env)
        if not paths['exodus'].is_file():
            raise AerofError(f'postpro.{current}.sh did not write {paths["exodus"]}.')
        runs[current] = paths
    return {'case': case_dir, 'simulation': simulation, 'ranks': ranks, **runs[simulation], 'runs': runs}


def main(argv=None):
    """Command line: run AERO-F on an existing .top mesh."""
    parser = argparse.ArgumentParser(description='Run AERO-F on a .top mesh and merge the results for ParaView.')
    parser.add_argument('mesh', type=Path, help='The .top mesh, e.g. data/cow1/cow1.top.')
    parser.add_argument('--simulation', choices=SIMULATIONS, default='pitching',
                        help='steady, unsteady (fixed body) or pitching (default; runs steady first, then pitches '
                             'from its solution).')
    parser.add_argument('--project', type=Path, help='Project folder (default: aerof/ next to the mesh).')
    parser.add_argument('--case',
                        help="Case name: its folder under simulations/ (default: the mesh's name). A new name starts "
                             'from the template decks; an existing case keeps its FluidFile.<simulation> decks.')
    parser.add_argument('--np', type=int,
                        help='MPI ranks; the mesh is split into as many subdomains (default: as many as the CPUs, '
                             f'up to {MAX_DEFAULT_RANKS}).')
    parser.add_argument('--native', action='store_true',
                        help='Use the AERO-F build in ~/frg (~/frg/aero_env.sh) instead of Docker.')
    args = parser.parse_args(argv)
    project = args.project if args.project is not None else args.mesh.parent / 'aerof'
    try:
        run = run_aerof(args.mesh, project, args.simulation, args.case, ranks=args.np, native=args.native)
    except (AerofError, ValueError, OSError) as error:
        sys.exit(f'error: {error}')
    print_outputs(run)
    return run


def print_outputs(run):
    """Print where each simulation of a run_aerof() result put its Exodus file and force history."""
    for simulation, paths in run['runs'].items():
        print(f"{simulation}: Exodus file for ParaView: {paths['exodus'].resolve()}")
        print(f"{simulation}: force history: {paths['forces'].resolve()}")


if __name__ == '__main__':
    main()
