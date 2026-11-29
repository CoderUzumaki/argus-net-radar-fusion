"""Spherical radar projection and gated, maximum-cardinality assignment per station."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def residual(observed, expected):
    delta = observed - expected
    delta[..., 1] = (delta[..., 1] + np.pi) % (2 * np.pi) - np.pi
    return delta


def gated_assignment(distances, gate, likelihood_costs=None):
    """Minimize cost among maximum-cardinality matchings inside the ellipsoidal gate."""
    eligible = distances <= gate
    if not eligible.any():
        return []
    raw = distances if likelihood_costs is None else likelihood_costs
    feasible = raw[eligible]
    span = feasible.max() - feasible.min()
    forbidden = (min(distances.shape) + 1) * (span + 1)
    costs = np.full(distances.shape, forbidden)
    costs[eligible] = feasible - feasible.min()
    rows, columns = linear_sum_assignment(costs)
    return [(i, j) for i, j in zip(rows, columns) if distances[i, j] <= gate]


def associate(tracks, radar, gate, *, likelihood_assignment=True):
    """Use nominal R for gating so distrust cannot widen a measurement's gate."""
    if not tracks or not radar.detections:
        return []
    keys = list(tracks)
    states = np.stack([track.ekf.x for track in tracks.values()])
    covariances = np.stack([track.ekf.P for track in tracks.values()])
    delta = states[:, ::2] - radar.position_m
    horizontal = np.hypot(delta[:, 0], delta[:, 1])
    distance = np.hypot(horizontal, delta[:, 2])
    valid = horizontal > 0  # Azimuth is unobservable on the vertical axis.
    azimuth = np.arctan2(delta[:, 1], delta[:, 0])
    elevation = np.arctan2(delta[:, 2], horizontal)
    unit = delta / np.where(valid, distance, 1)[:, None]
    az_dir = np.column_stack((-np.sin(azimuth), np.cos(azimuth), np.zeros_like(distance)))
    velocity = states[:, 1::2] - radar.velocity_m_s
    doppler = (unit * velocity).sum(axis=1)
    expected = np.column_stack((distance, azimuth, elevation, doppler))
    h = np.zeros((len(keys), 4, 6))
    h[:, 0, ::2] = unit
    h[:, 1, ::2] = az_dir / np.where(valid, horizontal, 1)[:, None]
    h[:, 2, ::2] = np.cross(unit, az_dir) / np.where(valid, distance, 1)[:, None]
    h[:, 3, ::2] = (velocity - doppler[:, None] * unit) / np.where(valid, distance, 1)[:, None]
    h[:, 3, 1::2] = unit
    projected = h @ covariances @ h.transpose(0, 2, 1)
    measurements = np.stack([r.measurement for r in radar.detections])
    variances = np.stack([r.variance for r in radar.detections])
    innovation = residual(measurements[None, :, :], expected[:, None, :])
    # A point in the gate ellipsoid must be inside each of its axis-aligned bounds.
    diagonal = projected.diagonal(axis1=1, axis2=2)[:, None, :] + variances
    rows, cols = np.where(valid[:, None] & (innovation**2 <= gate * diagonal).all(axis=2))
    costs = np.full((len(keys), len(measurements)), np.inf)
    likelihood = costs.copy() if likelihood_assignment else None
    if len(rows):
        s = projected[rows] + np.eye(4) * variances[cols, None, :]
        v = innovation[rows, cols]
        weighted = np.linalg.solve(s, v[..., None])[..., 0]
        costs[rows, cols] = np.maximum((v * weighted).sum(axis=1), 0)
        # A diffuse tentative prediction can have a tiny normalized residual
        # anywhere in its gate. Include the Gaussian volume term when ranking.
        if likelihood is not None:
            likelihood[rows, cols] = costs[rows, cols] + np.linalg.slogdet(s)[1]
    return [(keys[i], j, (expected[i], h[i]), float(np.sqrt(costs[i, j])))
            for i, j in gated_assignment(costs, gate, likelihood)]
