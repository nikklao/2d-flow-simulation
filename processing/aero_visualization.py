"""Read AERO-F Exodus fields and force histories for the results viewer."""
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file


def _decode_names(variable):
    values = np.asarray(variable[:])
    if values.ndim == 1:
        rows = [values]
    else:
        rows = values.reshape((-1, values.shape[-1]))
    return [
        b''.join(np.asarray(row).astype('S1').tolist()).decode('utf-8', 'replace').strip('\x00 ')
        for row in rows
    ]


def _read_coordinates(variables):
    if 'coordx' in variables and 'coordy' in variables:
        x = np.asarray(variables['coordx'][:], dtype=float).reshape(-1)
        y = np.asarray(variables['coordy'][:], dtype=float).reshape(-1)
    elif 'coord' in variables:
        coordinates = np.asarray(variables['coord'][:], dtype=float)
        if coordinates.ndim != 2 or coordinates.shape[0] < 2:
            raise ValueError('Exodus file does not contain 2D node coordinates.')
        x, y = coordinates[0].reshape(-1), coordinates[1].reshape(-1)
    else:
        raise ValueError('Exodus file does not contain node coordinates.')
    if len(x) != len(y) or len(x) < 3 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Exodus file contains invalid node coordinates.')
    return np.column_stack((x, y))


def _read_span(variables):
    """Return the mesh's thickness in z. (processing/mesh.py extrudes one layer of elements
    from z = 0, so every node is at z = 0 or at z = thickness)"""
    if 'coordz' not in variables:
        return None
    return float(np.ptp(np.asarray(variables['coordz'][:], dtype=float))) or None


def _collapse_projected_nodes(coordinates):
    unique, first, inverse = np.unique(coordinates, axis=0, return_index=True, return_inverse=True)
    if len(unique) == len(coordinates):
        return coordinates, np.arange(len(coordinates), dtype=np.int64)
    order = np.argsort(first)
    remap = np.empty(len(order), dtype=np.int64)
    remap[order] = np.arange(len(order))
    return unique[order], remap[inverse]


def _read_triangles(variables, node_map, coordinates):
    blocks = sorted(
        (name for name in variables if name.startswith('connect')),
        key=lambda name: int(name.removeprefix('connect') or 0),
    )
    triangles = []
    seen = set()
    for name in blocks:
        connectivity = np.asarray(variables[name][:], dtype=np.int64)
        if connectivity.ndim == 1:
            connectivity = connectivity.reshape(1, -1)
        if connectivity.ndim != 2 or connectivity.shape[1] < 3:
            raise ValueError(f'Exodus element block {name} has invalid connectivity.')
        connectivity = connectivity - 1
        if np.any(connectivity < 0) or np.any(connectivity >= len(node_map)):
            raise ValueError(f'Exodus element block {name} references an invalid node.')
        for element in connectivity:
            projected = list(dict.fromkeys(node_map[element].tolist()))
            if len(projected) < 3:
                continue
            if len(projected) > 3:
                center = coordinates[projected].mean(axis=0)
                angles = np.arctan2(
                    coordinates[projected, 1] - center[1],
                    coordinates[projected, 0] - center[0])
                projected = [projected[index] for index in np.argsort(angles)]
            for index in range(1, len(projected) - 1):
                triangle = (projected[0], projected[index], projected[index + 1])
                key = tuple(sorted(triangle))
                if key not in seen:
                    triangles.append(triangle)
                    seen.add(key)
    if not triangles:
        raise ValueError('Exodus file does not contain element connectivity.')
    return np.asarray(triangles, dtype=np.int64)


def _collapse_field(values, node_map, node_count):
    if len(node_map) == node_count:
        return values
    counts = np.bincount(node_map, minlength=node_count)
    collapsed = np.empty((len(values), node_count), dtype=float)
    for frame, row in enumerate(values):
        collapsed[frame] = np.bincount(
            node_map, weights=row, minlength=node_count) / counts
    return collapsed


def _field_variables(variables):
    if 'name_nod_var' not in variables:
        raise ValueError('Exodus file does not contain nodal field names.')
    names = _decode_names(variables['name_nod_var'])
    fields = {}
    for index, name in enumerate(names, 1):
        fields[name.strip().lower()] = variables.get(f'vals_nod_var{index}')
    return fields


def _read_field(fields, names, node_count, components=False):
    for name, variable in fields.items():
        if variable is None:
            continue
        if any(name == candidate or name.startswith(candidate + '_') or name.startswith(candidate + ' ')
               for candidate in names):
            values = np.asarray(variable[:], dtype=float)
            if values.ndim == 3 and components:
                if values.shape[1] == node_count:
                    return np.linalg.norm(values[..., :2], axis=-1)
                if values.shape[2] == node_count:
                    return np.linalg.norm(values[:, :2, :], axis=1)
            if values.ndim == 2:
                if values.shape[1] == node_count:
                    return values
                if values.shape[0] == node_count:
                    return values.T
            if values.ndim == 1 and values.size == node_count:
                return values.reshape(1, -1)
    raise ValueError(f'Exodus file is missing the {names[0]} nodal field.')


def _read_velocity(fields, node_count):
    variable = fields.get('velocity')
    if variable is not None:
        values = np.asarray(variable[:], dtype=float)
        if values.ndim == 3:
            if values.shape[1] == node_count:
                return np.linalg.norm(values[..., :2], axis=-1)
            if values.shape[2] == node_count:
                return np.linalg.norm(values[:, :2, :], axis=1)
        if values.ndim == 2:
            if values.shape[1] == node_count:
                return values
            if values.shape[0] == node_count:
                return values.T
        if values.ndim == 1 and values.size == node_count:
            return values.reshape(1, -1)

    components = {}
    for name in fields:
        normalized = ''.join(character for character in name if character.isalnum())
        if not normalized.startswith('velocity'):
            continue
        suffix = normalized[len('velocity'):]
        axis = 'x' if suffix in ('x', '1') else 'y' if suffix in ('y', '2') else None
        if axis is not None:
            components[axis] = _read_field(fields, (name,), node_count)
    if 'x' in components and 'y' in components:
        return np.hypot(components['x'], components['y'])
    raise ValueError('Exodus file is missing the velocity nodal field or its x/y components.')


def _read_rotation(fields, coordinates):
    """Return the mesh's rotation in the x-y plane at each frame, in degrees counter-clockwise, or None if the file
    has no Displacement field (the body does not move).

    It is the rigid rotation that best fits the nodes' displacements. The pitching deck turns the whole mesh with the
    body (Forced > Pitching > Domain = Volume), so this is the body's rotation. Measuring it avoids repeating AERO-F's
    pitching law, which is not a plain sine: the amplitude grows in at the start, so the first swing of a 10 degree
    pitch peaks near 9.4 degrees.
    """
    if not any(name.startswith('displacement') for name in fields):
        return None
    dx = _read_field(fields, ('displacementx', 'displacement_x'), len(coordinates))
    dy = _read_field(fields, ('displacementy', 'displacement_y'), len(coordinates))
    start = coordinates - coordinates.mean(axis=0)
    moved = start + np.stack((dx, dy), axis=-1)             # frames x nodes x 2
    moved -= moved.mean(axis=1, keepdims=True)
    # Least-squares rotation between two centred point sets: atan2(sum of cross products, sum of dot products).
    cross = (start[:, 0] * moved[..., 1] - start[:, 1] * moved[..., 0]).sum(axis=1)
    dot = (start * moved).sum(axis=(1, 2))
    return np.degrees(np.arctan2(cross, dot))


def load_exodus_fields(path):
    """Load pressure, velocity magnitude, Mach, coordinates, triangles, times, the mesh's rotation at each
    frame ('rotation', in degrees counter-clockwise; zero for a body that does not move) and the mesh's thickness
    in z ('span', None for a flat mesh)."""
    path = Path(path)
    try:
        with netcdf_file(path, mode='r', mmap=False) as dataset:
            variables = dataset.variables
            raw_coordinates = _read_coordinates(variables)
            span = _read_span(variables)
            coordinates, node_map = _collapse_projected_nodes(raw_coordinates)
            fields = _field_variables(variables)
            pressure = _read_field(fields, ('pressure',), len(raw_coordinates))
            velocity = _read_velocity(fields, len(raw_coordinates))
            mach = _read_field(fields, ('mach',), len(raw_coordinates))
            rotation = _read_rotation(fields, raw_coordinates)
            pressure = _collapse_field(pressure, node_map, len(coordinates))
            velocity = _collapse_field(velocity, node_map, len(coordinates))
            mach = _collapse_field(mach, node_map, len(coordinates))
            triangles = _read_triangles(variables, node_map, coordinates)
            times = np.asarray(variables['time_whole'][:], dtype=float).reshape(-1) \
                if 'time_whole' in variables else np.arange(len(pressure), dtype=float)
    except (KeyError, OSError, TypeError, ValueError) as error:
        raise ValueError(f'Could not read AERO-F Exodus file {path}: {error}') from error

    if rotation is None:
        rotation = np.zeros(len(pressure))
    frame_count = min(len(times), len(pressure), len(velocity), len(mach), len(rotation))
    if frame_count == 0:
        raise ValueError('Exodus file does not contain any field frames.')
    for name, values in (('pressure', pressure), ('velocity', velocity), ('Mach', mach)):
        if values.shape[1] != len(coordinates) or not np.isfinite(values[:frame_count]).all():
            raise ValueError(f'Exodus {name} field has invalid nodal values.')
    if not np.isfinite(times[:frame_count]).all():
        raise ValueError('Exodus file contains invalid frame times.')
    if not np.isfinite(rotation[:frame_count]).all():
        raise ValueError('Exodus displacement field has invalid nodal values.')
    return {
        'coordinates': coordinates,
        'triangles': triangles,
        'times': times[:frame_count],
        'pressure': pressure[:frame_count],
        'velocity': velocity[:frame_count],
        'mach': mach[:frame_count],
        'rotation': rotation[:frame_count],
        'span': span,
    }


def load_force_history(path):
    """Read AERO-F LiftandDrag.out (iteration, time, ..., drag, lift, moment)."""
    path = Path(path)
    rows = []
    with path.open(encoding='utf-8-sig') as file:
        for line_number, line in enumerate(file, 1):
            line = line.strip()
            if not line or line.startswith(('#', '!')):
                continue
            try:
                values = [float(token.replace('D', 'E').replace('d', 'e')) for token in line.split()]
            except ValueError:
                if not rows:
                    continue
                raise ValueError(f'Invalid force-history value on line {line_number}.')
            if len(values) < 6:
                raise ValueError(f'Force-history line {line_number} has fewer than six columns.')
            rows.append(values)
    if not rows:
        raise ValueError('Force history contains no samples.')
    if any(not np.isfinite(row).all() for row in map(np.asarray, rows)):
        raise ValueError('Force history contains non-finite values.')
    values = np.asarray(rows, dtype=float)
    return {'time': values[:, 1], 'drag': values[:, 4], 'lift': values[:, 5]}


def associated_force_history(exodus_path):
    """Find the AERO-F force file adjacent to a standard postpro.<simulation> Exodus file."""
    exodus_path = Path(exodus_path)
    postpro_name = exodus_path.parent.name
    if not postpro_name.startswith('postpro.'):
        return None
    simulation = postpro_name.removeprefix('postpro.')
    candidate = exodus_path.parent.parent / f'results.{simulation}' / 'LiftandDrag.out'
    return candidate if candidate.is_file() else None


def associated_deck(exodus_path):
    """Find the AERO-F deck (FluidFile.<simulation>) of a standard postpro.<simulation> Exodus file."""
    exodus_path = Path(exodus_path)
    postpro_name = exodus_path.parent.name
    if not postpro_name.startswith('postpro.'):
        return None
    candidate = exodus_path.parent.parent / f'FluidFile.{postpro_name.removeprefix("postpro.")}'
    return candidate if candidate.is_file() else None


def load_inlet_value(path, name):
    """Read a number from the Inlet block of an AERO-F deck, e.g. its Density; return None if the block does not set it."""
    value = None
    in_inlet = False
    for line in Path(path).read_text().splitlines():
        code = line.split('//', 1)[0].strip()               # without a trailing comment
        if code == 'under Inlet {':
            in_inlet = True
        elif in_inlet and code == '}':                      # end of block
            break
        elif in_inlet and code.split('=', 1)[0].strip() == name:
            value = float(code.split('=', 1)[1].rstrip('; '))
    return value


def load_inflow_angle(path):
    """Read the inflow angle in the mesh's x-y plane, in degrees, from an AERO-F deck: Beta in its Inlet block, where
    processing/aerof.py writes the angle of attack chosen for the run."""
    angle = load_inlet_value(path, 'Beta')
    if angle is None or not np.isfinite(angle):
        raise ValueError(f'{path} does not give the inflow angle (Beta under Inlet).')
    return angle


def load_dynamic_pressure(path):
    """Read the inflow's dynamic pressure, typically defined as 0.5 * Density * Velocity^22 
    [Pa] from the Inlet block of the AERO-F deck."""
    density, velocity = load_inlet_value(path, 'Density'), load_inlet_value(path, 'Velocity')
    if density is None or velocity is None:
        return None
    return 0.5 * density * velocity ** 2
