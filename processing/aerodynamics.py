"""Post-process aerodynamic pressure results."""
import csv
import json
from pathlib import Path

import numpy as np


def _pressure_name(array):
    names = {name.lower(): name for name in array.array_names}
    for candidate in ('pressure', 'p', 'pressure_pa', 'static_pressure'):
        if candidate in names:
            return names[candidate]
    raise ValueError("No pressure array found. Available arrays: " + ", ".join(array.array_names))


def load_pressure_pressure(result_path):
    """Load pressure values from a CSV or a VTK/Exodus file supported by PyVista."""
    path = Path(result_path)
    if path.suffix.lower() == '.csv':
        with path.open('r', newline='', encoding='utf-8-sig') as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise ValueError('Pressure CSV contains no rows.')
        keys = {key.strip().lower(): key for key in rows[0] if key}
        pressure_key = next((keys[name] for name in ('pressure', 'p', 'pressure_pa',
                                                     'static_pressure') if name in keys), None)
        if pressure_key is None:
            raise ValueError('Pressure CSV must contain a pressure, p, pressure_pa, or static_pressure column.')
        x_key = next((keys[name] for name in ('x', 'px', 'points_0') if name in keys), None)
        y_key = next((keys[name] for name in ('y', 'py', 'points_1') if name in keys), None)
        if x_key is None or y_key is None:
            raise ValueError('Pressure CSV must contain x and y columns.')
        points = np.array([[float(row[x_key]), float(row[y_key])] for row in rows], float)
        pressure = np.array([float(row[pressure_key]) for row in rows], float)
        return points, pressure

    try:
        import pyvista as pv
    except ImportError as error:
        raise ValueError('PyVista is required to read VTK or Exodus files.') from error
    grid = pv.read(str(path))
    if isinstance(grid, pv.MultiBlock):
        point_parts = []
        pressure_parts = []
        for block in grid:
            if block is None or not hasattr(block, 'array_names'):
                continue
            try:
                name = _pressure_name(block)
            except ValueError:
                continue
            values = np.asarray(block[name], float).reshape(-1)
            if values.size == block.n_points:
                block_points = np.asarray(block.points[:, :2], float)
            elif values.size == block.n_cells:
                block_points = np.asarray(block.cell_centers().points[:, :2], float)
            else:
                continue
            point_parts.append(block_points)
            pressure_parts.append(values)
        if not point_parts:
            raise ValueError('No pressure array found in the Exodus/VTK result.')
        return np.vstack(point_parts), np.concatenate(pressure_parts)
    pressure_name = _pressure_name(grid)
    pressure = np.asarray(grid[pressure_name], float).reshape(-1)
    points = np.asarray(grid.points[:, :2], float)
    if pressure.size == points.shape[0]:
        return points, pressure
    if pressure.size == grid.n_cells:
        centres = np.asarray(grid.cell_centers().points[:, :2], float)
        return centres, pressure
    raise ValueError('Pressure array length does not match points or cells.')


def pressure_forces(points, pressure, reference_pressure=0.0, reference_area=None):
    """Estimate pressure forces by integrating pressure over a closed 2D boundary.

    Uses ``F = -integral((p-p_ref) n ds)`` on polygon segments. Positive lift
    is +y (in image coordinates y upward); positive drag is +x downstream.
    """
    points = np.asarray(points, float)
    pressure = np.asarray(pressure, float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) != len(pressure):
        raise ValueError('Points must be an (N, 2) array with one pressure value per point.')
    if len(points) < 3:
        raise ValueError('At least three boundary points are required.')
    if not np.isfinite(points).all() or not np.isfinite(pressure).all():
        raise ValueError('Points and pressure values must be finite.')

    dp = pressure - float(reference_pressure)
    segment_start = points
    segment_end = np.roll(points, -1, axis=0)
    dx = segment_end[:, 0] - segment_start[:, 0]
    dy = segment_end[:, 1] - segment_start[:, 1]
    length = np.hypot(dx, dy)
    valid = length > 0
    if not np.any(valid):
        raise ValueError('Boundary has no length.')
    normal_x = dy[valid] / length[valid]
    normal_y = -dx[valid] / length[valid]
    segment_pressure = (dp[valid] + dp[np.roll(np.arange(len(dp)), -1)[valid]]) / 2
    force_x = -np.sum(segment_pressure * normal_x * length[valid])
    force_y = -np.sum(segment_pressure * normal_y * length[valid])

    if reference_area is not None:
        reference_area = float(reference_area)
        if reference_area <= 0 or not np.isfinite(reference_area):
            raise ValueError('Reference area must be a finite positive number.')
        coefficient_scale = 1.0 / reference_area
    else:
        coefficient_scale = None
    return {
        'drag': float(force_x),
        'lift': float(force_y),
        'pressure_integral_x': float(force_x),
        'pressure_integral_y': float(force_y),
        'coefficient_scale': coefficient_scale,
    }


def postprocess(result_path, reference_pressure=0.0, reference_area=None, output=None):
    """Post-process a result file and optionally write a JSON report."""
    points, pressure = load_pressure_pressure(result_path)
    report = pressure_forces(points, pressure, reference_pressure, reference_area)
    report['source'] = str(Path(result_path))
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        report['output'] = str(output)
    return report


def detect_stall_angle(angle_lift_csv, lift_column='lift', angle_column='angle'):
    """Estimate stall angle from a sweep using the point of maximum lift.

    This is a post-processing estimate, not a flow-separation criterion.
    """
    path = Path(angle_lift_csv)
    with path.open('r', newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError('Angle/lift CSV contains no rows.')
    available = {key.lower(): key for key in rows[0]}
    angle_key = available.get(angle_column.lower())
    lift_key = available.get(lift_column.lower())
    if angle_key is None or lift_key is None:
        raise ValueError(f'Angle/lift CSV must contain {angle_column} and {lift_column} columns.')
    angles = np.array([float(row[angle_key]) for row in rows], float)
    lifts = np.array([float(row[lift_key]) for row in rows], float)
    if len(angles) < 2 or not np.isfinite(angles).all() or not np.isfinite(lifts).all():
        raise ValueError('Angle/lift sweep must contain at least two finite rows.')
    index = int(np.argmax(lifts))
    return {
        'stall_angle': float(angles[index]),
        'peak_lift': float(lifts[index]),
        'source': str(path),
        'method': 'maximum lift point',
        'angle_column': angle_column,
        'lift_column': lift_column,
    }
