import numpy as np
import pytest
from scipy.io import netcdf_file

from processing.aero_visualization import (
    associated_force_history, load_exodus_fields, load_force_history,
)


def write_exodus(path, scale=1):
    with netcdf_file(path, mode='w') as dataset:
        dataset.createDimension('num_nodes', 4)
        dataset.createDimension('num_dim', 2)
        dataset.createDimension('num_elem', 2)
        dataset.createDimension('num_nod_per_el1', 3)
        dataset.createDimension('num_nod_var', 4)
        dataset.createDimension('len_name', 33)
        dataset.createDimension('time_step', 2)
        for name, values in (
                ('coordx', [0, scale, scale, 0]), ('coordy', [0, 0, scale, scale])):
            dataset.createVariable(name, 'd', ('num_nodes',))[:] = values
        dataset.createVariable('time_whole', 'd', ('time_step',))[:] = [0, 0.1]
        dataset.createVariable(
            'connect1', 'i', ('num_elem', 'num_nod_per_el1'))[:] = [[1, 2, 3], [1, 3, 4]]
        names = np.full((4, 33), b' ', dtype='S1')
        for index, name in enumerate(('Pressure', 'Mach', 'Velocity_x', 'Velocity_y')):
            names[index, :len(name)] = np.frombuffer(name.encode(), dtype='S1')
        dataset.createVariable(
            'name_nod_var', 'c', ('num_nod_var', 'len_name'))[:] = names
        fields = (
            [[100, 110, 120, 130], [200, 210, 220, 230]],
            [[0.2, 0.3, 0.4, 0.5], [0.4, 0.5, 0.6, 0.7]],
            [[3, 3, 3, 3], [4, 4, 4, 4]],
            [[4, 4, 4, 4], [3, 3, 3, 3]],
        )
        for index, values in enumerate(fields, 1):
            dataset.createVariable(
                f'vals_nod_var{index}', 'd', ('time_step', 'num_nodes'))[:] = values


def test_loads_nodal_fields_and_builds_triangle_mesh(tmp_path):
    path = tmp_path / 'case.unsteady.exo'
    write_exodus(path)

    fields = load_exodus_fields(path)

    np.testing.assert_array_equal(fields['times'], [0, 0.1])
    np.testing.assert_array_equal(fields['triangles'], [[0, 1, 2], [0, 2, 3]])
    np.testing.assert_array_equal(fields['pressure'][1], [200, 210, 220, 230])
    np.testing.assert_allclose(fields['velocity'], np.full((2, 4), 5))
    np.testing.assert_array_equal(fields['mach'][0], [0.2, 0.3, 0.4, 0.5])


def test_projects_thin_tetrahedral_mesh_to_a_unique_2d_surface(tmp_path):
    path = tmp_path / 'case.steady.exo'
    with netcdf_file(path, mode='w') as dataset:
        dataset.createDimension('num_nodes', 6)
        dataset.createDimension('num_elem', 2)
        dataset.createDimension('num_nod_per_el1', 4)
        dataset.createDimension('num_nod_var', 4)
        dataset.createDimension('len_name', 33)
        dataset.createDimension('time_step', 1)
        dataset.createVariable('coordx', 'd', ('num_nodes',))[:] = [0, 1, 0, 0, 1, 0]
        dataset.createVariable('coordy', 'd', ('num_nodes',))[:] = [0, 0, 1, 0, 0, 1]
        dataset.createVariable(
            'connect1', 'i', ('num_elem', 'num_nod_per_el1'))[:] = [[1, 2, 3, 4], [4, 5, 6, 2]]
        names = np.full((4, 33), b' ', dtype='S1')
        for index, name in enumerate(('Pressure', 'Mach', 'Velocity_x', 'Velocity_y')):
            names[index, :len(name)] = np.frombuffer(name.encode(), dtype='S1')
        dataset.createVariable(
            'name_nod_var', 'c', ('num_nod_var', 'len_name'))[:] = names
        for index, field in enumerate((
                [[10, 20, 30, 12, 22, 32]], [[0.1, 0.2, 0.3, 0.1, 0.2, 0.3]],
                [[3, 3, 3, 3, 3, 3]], [[4, 4, 4, 4, 4, 4]]), 1):
            dataset.createVariable(
                f'vals_nod_var{index}', 'd', ('time_step', 'num_nodes'))[:] = field

    fields = load_exodus_fields(path)

    assert len(fields['coordinates']) == 3
    assert fields['triangles'].shape == (1, 3)
    np.testing.assert_allclose(fields['pressure'][0], [11, 21, 31])
    np.testing.assert_allclose(fields['velocity'][0], 5)


def test_loads_solver_force_history_columns(tmp_path):
    path = tmp_path / 'LiftandDrag.out'
    path.write_text('# iteration time subcycles newton drag lift moment\n'
                    '0 0.0 0 0 1.5 2.5 0\n'
                    '10 0.1 0 1 1.7 2.8 0\n')

    result = load_force_history(path)

    np.testing.assert_array_equal(result['time'], [0, 0.1])
    np.testing.assert_array_equal(result['drag'], [1.5, 1.7])
    np.testing.assert_array_equal(result['lift'], [2.5, 2.8])


def test_finds_force_history_next_to_simulation_exodus(tmp_path):
    case = tmp_path / 'case'
    exodus = case / 'postpro.pitching' / 'case.pitching.exo'
    force_history = case / 'results.pitching' / 'LiftandDrag.out'
    exodus.parent.mkdir(parents=True)
    force_history.parent.mkdir(parents=True)
    exodus.touch()
    force_history.touch()

    assert associated_force_history(exodus) == force_history


def test_exodus_requires_aero_field_data(tmp_path):
    path = tmp_path / 'empty.exo'
    with netcdf_file(path, mode='w') as dataset:
        dataset.createDimension('num_nodes', 3)
        dataset.createVariable('coordx', 'd', ('num_nodes',))[:] = [0, 1, 0]
        dataset.createVariable('coordy', 'd', ('num_nodes',))[:] = [0, 0, 1]

    with pytest.raises(ValueError, match='nodal field names'):
        load_exodus_fields(path)
