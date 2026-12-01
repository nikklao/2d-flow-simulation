"""Pressure-based aerodynamic force estimates from ordered surface data."""
import csv
import math
from pathlib import Path

import numpy as np


def pressure_forces(points, pressure):
    """Integrate gauge pressure around an ordered, closed 2D body contour.

    Coordinates are in metres and pressure is in pascals. Returned forces are
    per unit span (N/m); pressure shear/skin-friction forces are not included.
    """
    points = np.asarray(points, dtype=float)
    pressure = np.asarray(pressure, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError('Each contour needs at least three ordered x,y points.')
    if pressure.shape != (len(points),):
        raise ValueError('There must be one pressure value for every contour point.')
    if not np.isfinite(points).all() or not np.isfinite(pressure).all():
        raise ValueError('Coordinates and pressure values must be finite.')

    following = np.roll(points, -1, axis=0)
    segments = following - points
    lengths = np.linalg.norm(segments, axis=1)
    if np.any(lengths == 0):
        raise ValueError('Contour contains consecutive duplicate points.')
    signed_area = 0.5 * np.sum(
        points[:, 0] * following[:, 1] - following[:, 0] * points[:, 1])
    if math.isclose(signed_area, 0.0, abs_tol=1e-14):
        raise ValueError('Contour must enclose a non-zero area.')

    segment_pressure = (pressure + np.roll(pressure, -1)) / 2
    orientation = 1.0 if signed_area > 0 else -1.0
    drag = np.sum(-orientation * segment_pressure * segments[:, 1])
    lift = np.sum(orientation * segment_pressure * segments[:, 0])
    return float(lift), float(drag)


def load_pressure_csv(path):
    """Read ordered contour rows from CSV and return per-angle force results.

    Required columns are x, y and pressure. An angle column is optional for a
    single case; accepted names include alpha, aoa and angle_of_attack_deg.
    """
    path = Path(path)
    with path.open(newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError('CSV must have a header row.')
        columns = {name.strip().lower().replace(' ', '_'): name
                   for name in reader.fieldnames}
        required = ('x', 'y', 'pressure')
        missing = [name for name in required if name not in columns]
        if missing:
            raise ValueError(f'CSV is missing required column(s): {", ".join(missing)}.')
        angle_column = next(
            (columns[name] for name in
             ('angle_of_attack_deg', 'angle_of_attack', 'alpha', 'aoa')
             if name in columns), None)

        grouped = {}
        for line_number, row in enumerate(reader, 2):
            try:
                alpha = float(row[angle_column]) if angle_column else 0.0
                x = float(row[columns['x']])
                y = float(row[columns['y']])
                pressure = float(row[columns['pressure']])
            except (TypeError, ValueError) as error:
                raise ValueError(f'Invalid numeric value on CSV line {line_number}.') from error
            if not all(math.isfinite(value) for value in (alpha, x, y, pressure)):
                raise ValueError(f'Non-finite numeric value on CSV line {line_number}.')
            grouped.setdefault(alpha, {'points': [], 'pressure': []})
            grouped[alpha]['points'].append((x, y))
            grouped[alpha]['pressure'].append(pressure)

    if not grouped:
        raise ValueError('CSV contains no pressure samples.')
    results = []
    for alpha in sorted(grouped):
        case = grouped[alpha]
        lift, drag = pressure_forces(case['points'], case['pressure'])
        points = np.asarray(case['points'], dtype=float)
        results.append({
            'alpha': alpha,
            'lift': lift,
            'drag': drag,
            'points': points,
            'pressure': np.asarray(case['pressure'], dtype=float),
        })
    return results


def estimate_stall_angle(results):
    """Estimate stall onset as peak pressure lift when later lift drops."""
    if len(results) < 3:
        return None
    peak_index = max(range(len(results)), key=lambda index: results[index]['lift'])
    peak = results[peak_index]
    if peak_index == len(results) - 1:
        return None
    if not any(result['lift'] < peak['lift'] for result in results[peak_index + 1:]):
        return None
    return float(peak['alpha'])
