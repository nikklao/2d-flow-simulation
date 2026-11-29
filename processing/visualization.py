"""Create standalone pressure and velocity plots without a separate GUI."""
import csv
from pathlib import Path

import numpy as np


def _pressure_name(names):
    names_by_lowercase = {str(name).lower(): name for name in names}
    for candidate in ('pressure', 'p', 'pressure_pa', 'static_pressure'):
        if candidate in names_by_lowercase:
            return names_by_lowercase[candidate]
    return None


def _velocity_name(names):
    names_by_lowercase = {str(name).lower(): name for name in names}
    for candidate in ('velocity', 'velocityvector', 'velocity_vector', 'velocityvector'):
        if candidate in names_by_lowercase:
            return names_by_lowercase[candidate]
    for name in names:
        text = str(name).lower()
        if 'velocity' in text or text in ('u', 'v'):
            return name
    return None


def visualize_result(result_path, output=None):
    """Write a 2D pressure contour and optional velocity quiver PNG."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    try:
        import pyvista as pv
    except ImportError as error:
        raise ValueError('PyVista is required to visualize VTK or Exodus results.') from error

    path = Path(result_path)
    points = None
    pressure = None
    velocity = None

    if path.suffix.lower() == '.csv':
        with path.open('r', newline='', encoding='utf-8-sig') as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise ValueError('Visualization CSV contains no rows.')
        keys = {str(key).strip().lower(): key for key in rows[0] if key}
        x_key = next((keys[name] for name in ('x', 'px', 'points_0') if name in keys), None)
        y_key = next((keys[name] for name in ('y', 'py', 'points_1') if name in keys), None)
        p_key = next((keys[name] for name in ('pressure', 'p', 'pressure_pa',
                                              'static_pressure') if name in keys), None)
        if x_key is None or y_key is None:
            raise ValueError('Visualization CSV must contain x and y columns.')
        points = np.array([[float(row[x_key]), float(row[y_key])] for row in rows], float)
        if p_key is not None:
            pressure = np.array([float(row[p_key]) for row in rows], float)
    else:
        grid = pv.read(str(path))
        if isinstance(grid, pv.MultiBlock):
            blocks = [block for block in grid if block is not None]
        else:
            blocks = [grid]
        point_parts = []
        pressure_parts = []
        velocity_parts = []
        for block in blocks:
            if not hasattr(block, 'array_names'):
                continue
            block_points = np.asarray(block.points[:, :2], float)
            names = list(block.point_data.keys()) + list(block.cell_data.keys())
            p_name = _pressure_name(names)
            v_name = _velocity_name(names)
            if p_name is not None:
                container = block.point_data if p_name in block.point_data else block.cell_data
                p_values = np.asarray(container[p_name], float).reshape(-1)
                if p_values.size == block.n_points:
                    p_points = block_points
                elif p_values.size == block.n_cells:
                    p_points = np.asarray(block.cell_centers().points[:, :2], float)
                else:
                    p_values = None
                    p_points = None
                if p_values is not None:
                    point_parts.append(p_points)
                    pressure_parts.append(p_values)
            if v_name is not None:
                container = block.point_data if v_name in block.point_data else block.cell_data
                v_values = np.asarray(container[v_name], float)
                if v_values.size == block.n_points * v_values.shape[-1]:
                    velocity_parts.append((block_points, v_values.reshape(-1, v_values.shape[-1])))
        if point_parts:
            points = np.vstack(point_parts)
            pressure = np.concatenate(pressure_parts)
        if velocity_parts:
            velocity_points, velocity_values = zip(*velocity_parts)
            points = np.vstack(velocity_points)
            velocity = np.vstack(velocity_values)
            if pressure is None:
                pressure = None

    if output is None:
        output = path.with_suffix('.visualization.png')
    else:
        output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(figsize=(9, 6))
    if pressure is not None:
        pressure = np.asarray(pressure).reshape(-1)
        if len(points) == len(pressure):
            plotted = axes.tricontourf(points[:, 0], points[:, 1], pressure, levels=30,
                                       cmap='RdBu_r')
            figure.colorbar(plotted, ax=axes, label='Pressure')
        else:
            axes.scatter(points[:, 0], points[:, 1], s=8)
    else:
        axes.scatter(points[:, 0], points[:, 1], s=4, color='#1f77b4')

    if velocity is not None and len(points) == len(velocity):
        vectors = np.asarray(velocity)
        if vectors.shape[1] >= 2:
            stride = max(1, len(points) // 800)
            axes.quiver(points[::stride, 0], points[::stride, 1],
                        vectors[::stride, 0], vectors[::stride, 1],
                        color='#1a1a1a', alpha=0.7, pivot='mid')

    axes.set_aspect('equal', adjustable='box')
    axes.set_xlabel('Horizontal coordinate')
    axes.set_ylabel('Vertical coordinate')
    axes.set_title('AERO-F pressure and velocity visualization')
    axes.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return str(output)
