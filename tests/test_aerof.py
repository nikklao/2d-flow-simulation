"""Tests for the AERO-F case setup and commands. The tests that run AERO-F are skipped without Docker and its image."""
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

from processing.aerof import (IMAGE, SIMULATIONS, AerofRunner, check_mesh, choose_ranks, docker_command, quarter_chord,
                              run_aerof, set_inlet_conditions, setup_case)
from processing.edge_points import DATA_DIR
from processing.mesh import mesh


@pytest.fixture(scope='module')
def diamond_mesh(tmp_path_factory):
    """A small mesh of a diamond whose tip (the trailing edge) is on the right."""
    path = tmp_path_factory.mktemp('mesh') / 'diamond.top'
    points = np.array([[100, 50], [50, 40], [0, 50], [50, 60]], dtype=float)
    mesh(points, path, radius=4.0, size_far=1.0, thickness=0.1)
    return path


def code_lines(deck):
    """The lines of a deck that are not comments."""
    return [line for line in deck.splitlines() if not line.lstrip().startswith('//')]


def test_quarter_chord_is_a_quarter_from_the_leading_edge(diamond_mesh):
    # mesh() puts the trailing edge at the origin and scales the chord to 1, so the body spans x in [-1, 0].
    np.testing.assert_allclose(quarter_chord(diamond_mesh), [-0.75, 0.0], atol=1e-9)


def test_setup_case_writes_decks_and_scripts(diamond_mesh, tmp_path):
    case = setup_case(diamond_mesh, tmp_path / 'aerof')
    assert case == tmp_path / 'aerof' / 'simulations' / 'diamond'   # default case name: the mesh's name
    assert (tmp_path / 'aerof' / 'sources' / 'mesh.top').read_bytes() == diamond_mesh.read_bytes()
    assert (tmp_path / 'aerof' / 'prepro.sh').is_file()
    for simulation in SIMULATIONS:
        for script in ('run', 'postpro', 'clean'):
            assert b'\r\n' not in (case / f'{script}.{simulation}.sh').read_bytes()   # bash needs Unix line endings
        deck = (case / f'FluidFile.{simulation}').read_bytes().decode()
        assert '\r\n' not in deck and '$' not in deck
        assert 'GeometryPrefix = "../../data/fluidmodel";' in deck
        assert f'Prefix = "./results.{simulation}/";' in deck
        assert f'Prefix = "./references.{simulation}/";' in deck
        assert re.search(r'\bXM = -0\.750000;', deck) and re.search(r'\bYM = -?0\.000000;', deck)
    pitching = (case / 'FluidFile.pitching').read_text()
    for key in ('X11', 'X21'):
        assert re.search(rf'\b{key} = -0\.750000;', pitching)
    for key in ('Y11', 'Y21'):
        assert re.search(rf'\b{key} = -?0\.000000;', pitching)
    # pitching starts from the steady solution; the other two start from uniform flow
    assert any('Solution = "references.steady/Solution";' in line for line in code_lines(pitching))
    for simulation in ('steady', 'unsteady'):
        assert not any('references.' in line for line in code_lines((case / f'FluidFile.{simulation}').read_text())
                       if 'Prefix' not in line)


def test_setup_case_keeps_edited_decks(diamond_mesh, tmp_path):
    case = setup_case(diamond_mesh, tmp_path, 'tuned')
    deck = case / 'FluidFile.pitching'
    deck.write_text(deck.read_text().replace('MaxTime = 0.2;', 'MaxTime = 0.1;'))
    setup_case(diamond_mesh, tmp_path, 'tuned')
    assert 'MaxTime = 0.1;' in deck.read_text()
    setup_case(diamond_mesh, tmp_path, 'tuned', overwrite_decks=True)
    assert 'MaxTime = 0.2;' in deck.read_text()


def test_flow_settings_update_existing_decks_without_replacing_other_edits(diamond_mesh, tmp_path):
    case = setup_case(diamond_mesh, tmp_path / 'aerof')
    steady = case / 'FluidFile.steady'
    steady.write_text(steady.read_text().replace('MaxIts = 500;', 'MaxIts = 20;'))
    for speed, angle in ((40.0, -3.0), (80.0, 7.0)):
        set_inlet_conditions(case, ['steady', 'pitching'], speed, angle)
        for simulation in ('steady', 'pitching'):
            text = (case / f'FluidFile.{simulation}').read_text()
            inlet = text.split('under Inlet {', 1)[1].split('}', 1)[0]
            assert inlet.count('Velocity =') == 1
            assert f'Velocity = {speed};' in inlet
            assert 'Mach =' not in inlet
            assert 'Alpha = 0.0;' in inlet and f'Beta = {angle};' in inlet
            assert 'Density = 1.3;' in inlet and 'Pressure = 100000.0;' in inlet
            assert 'Beta = 0.3333333333333333' in text
    assert 'MaxIts = 20;' in steady.read_text()
    assert 'Mach = 0.2;' in (case / 'FluidFile.unsteady').read_text()


@pytest.mark.parametrize('settings', [
    {'velocity': 0}, {'velocity': -1}, {'velocity': float('nan')}, {'velocity': float('inf')},
    {'angle_of_attack': -91}, {'angle_of_attack': 91}, {'angle_of_attack': float('nan')},
])
def test_invalid_flow_settings_are_rejected_before_docker_starts(tmp_path, settings):
    with pytest.raises(ValueError):
        run_aerof(tmp_path / 'missing.top', tmp_path / 'aerof', **settings)
    assert not (tmp_path / 'aerof').exists()


def test_meshes_with_unused_nodes_are_refused(tmp_path):
    path = tmp_path / 'unused.top'
    path.write_text('Nodes FluidNodes\n1 0 0 0\n2 1 0 0\n3 0 1 0\n4 0 0 1\n5 9 9 9\n'
                    'Elements FluidMesh_0 using FluidNodes\n1 5 1 2 3 4\n')
    with pytest.raises(ValueError, match='1 node'):
        check_mesh(path)
    with pytest.raises(ValueError):
        setup_case(path, tmp_path / 'aerof')
    assert not (tmp_path / 'aerof').exists()


def test_unknown_simulation_or_rank_count_is_refused_before_docker_starts(diamond_mesh, tmp_path):
    with pytest.raises(ValueError, match='simulation'):
        run_aerof(diamond_mesh, tmp_path / 'aerof', 'hovering')
    for ranks in (0, 2.5):
        with pytest.raises(ValueError, match='ranks'):
            run_aerof(diamond_mesh, tmp_path / 'aerof', 'steady', ranks=ranks)
    assert not (tmp_path / 'aerof').exists()


def test_choose_ranks():
    assert [choose_ranks(cpus) for cpus in (0, 1, 3, 4, 7, 12, 16, 48)] == [1, 1, 3, 4, 7, 12, 16, 16]


def test_docker_command_mounts_project_and_passes_settings(tmp_path):
    command = docker_command(tmp_path, Path('simulations', 'diamond'), 'run.pitching.sh',
                             env={'NPF': 4}, user='1000:1000', name='aerof-test')
    assert command[:3] == ['docker', 'run', '--rm']
    assert command[command.index('-v') + 1] == f'{tmp_path.resolve()}:/work'
    assert command[command.index('-w') + 1] == str(PurePosixPath('/work/simulations/diamond'))
    assert command[command.index('--user') + 1] == '1000:1000'
    assert command[command.index('--name') + 1] == 'aerof-test'
    assert 'NPF=4' in command
    assert command[-3:] == [IMAGE, 'bash', 'run.pitching.sh']
    project_command = docker_command(tmp_path, '.', 'prepro.sh')   # the project folder itself
    assert project_command[project_command.index('-w') + 1] == '/work'


def docker_ready():
    """True if Docker runs here and already has the AERO-F image (the tests never download it)."""
    if shutil.which('docker') is None:
        return False
    if subprocess.run(['docker', 'info'], capture_output=True).returncode != 0:
        return False
    return subprocess.run(['docker', 'image', 'inspect', IMAGE], capture_output=True).returncode == 0


@pytest.fixture
def data_tmp_path():
    """A temporary folder in data/, where the app puts real AERO-F projects, removed afterwards.

    Docker Desktop lets containers mount only the host folders it shares (on Linux only the home folder by default,
    so not /tmp, where pytest's tmp_path is).
    """
    DATA_DIR.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix='pytest-', dir=DATA_DIR))
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


def native_ready():
    """True on a computer with the FRG's own AERO-F build (~/frg/aero_env.sh)."""
    return (Path.home() / 'frg' / 'aero_env.sh').is_file()


BUILDS = [
    pytest.param(False, id='docker', marks=pytest.mark.skipif(not docker_ready(), reason='no Docker or no AERO-F image')),
    pytest.param(True, id='native', marks=pytest.mark.skipif(not native_ready(), reason='no ~/frg/aero_env.sh')),
]


def read_xpost(path):
    """Return [(time, values at every node), ...] from a merged .xpost text file (scalar fields)."""
    lines = Path(path).read_text().split('\n')
    nodes = int(lines[1])
    frames = []
    for start in range(2, len(lines) - nodes, nodes + 1):
        frames.append((float(lines[start]), np.array(lines[start + 1:start + 1 + nodes], dtype=float)))
    return frames


def shorten(case, simulation, old, new):
    """Edit a deck of the case so the test runs only a few steps."""
    deck = case / f'FluidFile.{simulation}'
    text = deck.read_text()
    assert old in text
    deck.write_text(text.replace(old, new))


def final_time(forces):
    rows = [line.split() for line in forces.read_text().splitlines() if not line.startswith('#')]
    return float(rows[-1][1])


def run_script(runner, project, workdir, script, npf):
    """Run one case script with NPF=npf, as AerofRunner.run does, but return (exit code, its output)."""
    command = runner.command(project, workdir, script, {'NPF': npf})
    result = subprocess.run(command, env={**os.environ, 'NPF': str(npf)}, capture_output=True, text=True)
    return result.returncode, result.stdout + result.stderr


@pytest.mark.parametrize('native', BUILDS)
def test_pitching_runs_steady_first_and_starts_from_its_solution(diamond_mesh, data_tmp_path, native):
    project = data_tmp_path / 'aerof'
    case = setup_case(diamond_mesh, project, 'short')
    shorten(case, 'steady', 'MaxIts = 1000;', 'MaxIts = 20;')
    shorten(case, 'pitching', 'MaxTime = 0.2;', 'MaxTime = 0.005;')
    run = run_aerof(diamond_mesh, project, 'pitching', 'short', ranks=3, native=native, echo=lambda *args: None)
    assert list(run['runs']) == ['steady', 'pitching']
    assert run['exodus'] == case / 'postpro.pitching' / 'short.pitching.exo' and run['exodus'].stat().st_size > 0
    assert run['runs']['steady']['exodus'].stat().st_size > 0
    assert final_time(run['forces']) == pytest.approx(0.005)       # the run reached MaxTime
    # the pitching run's first frame (t = 0) is the steady run's final field
    steady = read_xpost(case / 'postpro.steady' / 'Mach.xpost')
    pitching = read_xpost(case / 'postpro.pitching' / 'Mach.xpost')
    assert pitching[0][0] == 0.0
    np.testing.assert_array_equal(pitching[0][1], steady[-1][1])
    assert np.ptp(steady[-1][1]) > 0.01                               # and that field is not the uniform inflow

    # Restart and result files are in the node order of the split they were computed on (3 subdomains here), so after
    # the mesh is split for 2 ranks, pitching may not start from them and postpro may not merge them.
    runner = AerofRunner(native=native, echo=lambda *args: None)
    workdir = case.relative_to(project)
    assert run_script(runner, project, '.', 'prepro.sh', 2)[0] == 0
    for script in ('run.pitching.sh', 'postpro.steady.sh'):
        code, output = run_script(runner, project, workdir, script, 2)
        assert code != 0 and 'split into 3 subdomains, but it is now split into 2' in output
    # The same rank count gives the same split again, and with it the files become usable.
    assert run_script(runner, project, '.', 'prepro.sh', 3)[0] == 0
    assert run_script(runner, project, workdir, 'postpro.steady.sh', 3)[0] == 0


@pytest.mark.parametrize('native', BUILDS)
def test_unsteady_starts_from_uniform_flow(diamond_mesh, data_tmp_path, native):
    project = data_tmp_path / 'aerof'
    case = setup_case(diamond_mesh, project)
    shorten(case, 'unsteady', 'MaxTime = 0.2;', 'MaxTime = 0.005;')
    run = run_aerof(diamond_mesh, project, 'unsteady', ranks=1, native=native, echo=lambda *args: None)   # 1 subdomain
    assert list(run['runs']) == ['unsteady'] and not (case / 'results.steady').exists()
    assert run['exodus'] == case / 'postpro.unsteady' / 'diamond.unsteady.exo' and run['exodus'].stat().st_size > 0
    assert final_time(run['forces']) == pytest.approx(0.005, abs=0.001)   # time-step cuts can overshoot MaxTime
    first = read_xpost(case / 'postpro.unsteady' / 'Mach.xpost')[0]
    assert first[0] == 0.0
    np.testing.assert_allclose(first[1], 0.4)                       # free-stream Mach everywhere


@pytest.mark.skipif(not docker_ready(), reason='no Docker or no AERO-F image')
def test_docker_uses_the_selected_speed_and_angle_on_each_run(diamond_mesh, data_tmp_path):
    project = data_tmp_path / 'aerof'
    case = setup_case(diamond_mesh, project)
    shorten(case, 'unsteady', 'MaxTime = 0.2;', 'MaxTime = 0.002;')
    for speed, angle in ((42.0, -7.0), (60.0, 6.0)):
        result = run_aerof(diamond_mesh, project, 'unsteady', ranks=1,
                           velocity=speed, angle_of_attack=angle, echo=lambda *args: None)
        lines = (case / 'postpro.unsteady/Velocity.xpost').read_text().splitlines()
        nodes = int(lines[1])
        velocities = np.array([line.split() for line in lines[3:3 + nodes]], dtype=float)
        expected = [speed * np.cos(np.deg2rad(angle)), speed * np.sin(np.deg2rad(angle)), 0.0]
        # The solver's text export rounds the field values to a few significant digits.
        np.testing.assert_allclose(velocities, np.tile(expected, (nodes, 1)), rtol=5e-5, atol=1e-8)
        assert result['exodus'].stat().st_size > 0
