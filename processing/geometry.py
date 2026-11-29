"""Small geometry transformations for airfoil optimization studies."""
import math

import numpy as np


def deform_outline(points, angle_of_attack=0.0, thickness_scale=1.0,
                   camber_scale=0.0):
    """Rotate and deform a closed outline in normalized image coordinates.

    ``angle_of_attack`` rotates clockwise in image coordinates. A positive
    thickness_scale expands/reduces the outline about its bounding box center.
    ``camber_scale`` shifts the y-coordinate by an approximate parabolic camber
    after normalizing x to the horizontal chord.
    """
    points = np.asarray(points, float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError('Geometry must contain at least three (x, y) points.')
    if not np.isfinite(points).all():
        raise ValueError('Geometry coordinates must be finite.')
    if not np.isfinite(thickness_scale) or thickness_scale <= 0:
        raise ValueError('Thickness scale must be a finite positive number.')
    if not np.isfinite(camber_scale) or not np.isfinite(angle_of_attack):
        raise ValueError('Camber and angle of attack must be finite numbers.')

    result = points.copy()
    low = result.min(axis=0)
    high = result.max(axis=0)
    centre = (low + high) / 2
    result = (result - centre) * np.array([1.0, thickness_scale])
    chord_min, chord_max = low[0], high[0]
    if chord_max > chord_min:
        normalized_x = np.clip((points[:, 0] - chord_min) / (chord_max - chord_min), 0, 1)
        camber = camber_scale * (4 * normalized_x * (1 - normalized_x))
        result[:, 1] -= camber

    angle = math.radians(float(angle_of_attack))
    cosine, sine = math.cos(angle), math.sin(angle)
    result = result @ np.array([[cosine, -sine], [sine, cosine]])
    return result
