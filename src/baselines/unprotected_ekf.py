"""Centralized constant-velocity EKF with per-station one-to-one association."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from filterpy.common import Q_discrete_white_noise
from filterpy.kalman import ExtendedKalmanFilter
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2
import yaml

from src.simulator.airspace import DEFAULT_SCENARIO
from src.simulator.radar_network import cartesian_to_spherical, spherical_to_cartesian

if TYPE_CHECKING:
    from src.simulator.episode_runner import Detection, RadarScan


@dataclass
class _Track:
    ekf: ExtendedKalmanFilter
    hits: int = 1
    missed_scans: int = 0


@dataclass(frozen=True)
class RadarInnovations:
    mean_distance: float  # Mean pre-update Mahalanobis innovation magnitude.
    unmatched_count: int


def _basis(azimuth, elevation):
    """Orthonormal radial, azimuthal and elevational directions."""
    ca, sa = np.cos(azimuth), np.sin(azimuth)
    ce, se = np.cos(elevation), np.sin(elevation)
    return np.array([[ce * ca, ce * sa, se], [-sa, ca, 0], [-se * ca, -se * sa, ce]])


def _initiate(report: Detection, radar: RadarScan, velocity_std: float) -> _Track:
    distance, azimuth, elevation, doppler = report.measurement
    basis = _basis(azimuth, elevation)
    unit = basis[0]
    ekf = ExtendedKalmanFilter(dim_x=6, dim_z=4)
    ekf.x = np.empty(6)
    ekf.x[::2] = spherical_to_cartesian((distance, azimuth, elevation), radar.position_m)
    ekf.x[1::2] = radar.velocity_m_s + doppler * unit
    # Propagate the polar report's uncertainty through the inverse measurement.
    inverse = np.zeros((6, 4))
    inverse[::2, :3] = basis.T * [1, distance * np.cos(elevation), distance]
    inverse[1::2, 1:3] = basis[1:].T * [doppler * np.cos(elevation), doppler]
    inverse[1::2, 3] = unit
    ekf.P = (inverse * report.variance) @ inverse.T
    ekf.P[1::2, 1::2] += velocity_std**2 * (basis[1:].T @ basis[1:])
    return _Track(ekf)


def _project(state, radar):
    position = state[::2]
    distance, azimuth, elevation = cartesian_to_spherical(position, radar.position_m)
    horizontal = np.linalg.norm((position - radar.position_m)[:2])
    if horizontal == 0:
        # Azimuth is unobservable on the vertical axis.
        return None
    unit, az_dir, el_dir = _basis(azimuth, elevation)
    velocity = state[1::2] - radar.velocity_m_s
    doppler = unit @ velocity
    h = np.zeros((4, 6))
    h[0, ::2] = unit
    h[1, ::2] = az_dir / horizontal
    h[2, ::2] = el_dir / distance
    h[3, ::2] = (velocity - doppler * unit) / distance
    h[3, 1::2] = unit
    return np.array([distance, azimuth, elevation, doppler]), h


def _residual(observed, expected):
    residual = observed - expected
    residual[..., 1] = (residual[..., 1] + np.pi) % (2 * np.pi) - np.pi
    return residual


def _associate(tracks, radar, gate):
    """Gate in 4D innovation space before finding a maximum-cardinality assignment."""
    reports = radar.detections
    if not tracks or not reports:
        return []
    measurements = np.stack([report.measurement for report in reports])
    covariances = np.stack([np.diag(report.variance) for report in reports])
    ids = list(tracks)
    # A forbidden edge costs more than every feasible edge in an assignment combined.
    forbidden = (min(len(ids), len(reports)) + 1) * gate
    costs = np.full((len(ids), len(reports)), forbidden)
    projections = []
    for row, key in enumerate(ids):
        ekf = tracks[key].ekf
        projection = _project(ekf.x, radar)
        projections.append(projection)
        if projection is None:
            continue
        expected, h = projection
        innovation = _residual(measurements, expected)
        s = (h @ ekf.P @ h.T) + covariances
        weighted = np.linalg.solve(s, innovation[..., None])[..., 0]
        distances = np.sum(innovation * weighted, axis=1)
        costs[row] = np.where(distances <= gate, distances, forbidden)

    rows, cols = linear_sum_assignment(costs)
    return [(ids[i], j, projections[i], float(np.sqrt(costs[i, j])))
            for i, j in zip(rows, cols) if costs[i, j] <= gate]


def track_scans(
    scans: list[dict[str, RadarScan]], times_s: NDArray[np.float64],
    config_path: Path = DEFAULT_SCENARIO,
    *, innovations: list[dict[str, RadarInnovations]] | None = None,
) -> list[dict[int, NDArray[np.float64]]]:
    """Return confirmed track states and optionally collect per-station diagnostics."""
    with config_path.open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)["ekf"]
    if len(times_s) != len(scans) or not np.all(np.isfinite(times_s)) or np.any(np.diff(times_s) <= 0):
        raise ValueError("Each scan needs a finite, strictly increasing timestamp")
    gate = chi2.ppf(settings["gate_probability"], df=4)
    tracks: dict[int, _Track] = {}
    next_id = 0
    history = []
    for index, scan in enumerate(scans):
        if index:
            dt = times_s[index] - times_s[index - 1]
            transition = np.kron(np.eye(3), [[1, dt], [0, 1]])
            noise = Q_discrete_white_noise(dim=2, dt=dt, block_size=3,
                                           var=settings["acceleration_std_m_s2"]**2)
            for track in tracks.values():
                track.ekf.F, track.ekf.Q = transition, noise
                track.ekf.predict()
                track.missed_scans += 1
        scan_innovations = {}
        for name, radar in scan.items():
            assigned = set()
            distances = []
            for key, j, (expected, h), distance in _associate(tracks, radar, gate):
                report = radar.detections[j]
                track = tracks[key]
                # Both values were linearized at this track's current prior.
                track.ekf.update(report.measurement, lambda _: h, lambda _: expected,
                                 R=np.diag(report.variance), residual=_residual)
                track.hits += 1
                track.missed_scans = 0
                assigned.add(j)
                distances.append(distance)
            if innovations is not None:
                scan_innovations[name] = RadarInnovations(
                    sum(distances) / len(distances) if distances else 0.0,
                    len(radar.detections) - len(assigned),
                )
            for j, report in enumerate(radar.detections):
                if j not in assigned:
                    tracks[next_id] = _initiate(report, radar, settings["initial_tangential_velocity_std_m_s"])
                    next_id += 1

        if innovations is not None:
            innovations.append(scan_innovations)

        confirmed = {}
        for key, track in list(tracks.items()):
            mature = track.hits >= settings["confirmation_hits"]
            tolerance = settings["max_missed_scans"] if mature else 0
            if track.missed_scans > tolerance:
                del tracks[key]
            elif mature:
                confirmed[key] = track.ekf.x.copy()
        history.append(confirmed)
    return history
