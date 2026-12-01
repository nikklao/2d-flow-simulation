"""Checks for pressure-based aerodynamic force integration and CSV loading."""
import csv

import numpy as np
import pytest

from processing.aero_post import (
    estimate_stall_angle, load_pressure_csv, pressure_forces,
)


def test_uniform_pressure_on_closed_body_has_zero_resultant():
    points = np.array([[0, 0], [2, 0], [2, 1], [0, 1]], dtype=float)
    lift, drag = pressure_forces(points, np.full(4, 1000.0))
    assert lift == pytest.approx(0)
    assert drag == pytest.approx(0)


def test_pressure_forces_are_independent_of_contour_orientation():
    points = np.array([[0, 0], [2, 0], [2, 1], [0, 1]], dtype=float)
    pressures = np.array([10, 20, 40, 30], dtype=float)
    forward = pressure_forces(points, pressures)
    reverse = pressure_forces(points[::-1], pressures[::-1])
    assert forward == pytest.approx(reverse)


def test_csv_groups_ordered_points_by_angle_and_estimates_stall(tmp_path):
    path = tmp_path / 'pressure.csv'
    points = [(0, 0), (1, 0), (1, 1), (0, 1)]
    with path.open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['angle_of_attack_deg', 'x', 'y', 'pressure'])
        for angle, top_pressure in ((0, 10), (5, 20), (10, 30), (15, 25)):
            for (x, y), pressure in zip(points, (top_pressure, top_pressure, 0, 0)):
                writer.writerow([angle, x, y, pressure])

    results = load_pressure_csv(path)
    assert [result['alpha'] for result in results] == [0, 5, 10, 15]
    assert estimate_stall_angle(results) == 10
    assert results[2]['lift'] > results[3]['lift']


def test_csv_requires_numeric_ordered_contour_samples(tmp_path):
    path = tmp_path / 'bad.csv'
    path.write_text('x,y,pressure\n0,0,1\n1,0,2\n')
    with pytest.raises(ValueError, match='at least three'):
        load_pressure_csv(path)
