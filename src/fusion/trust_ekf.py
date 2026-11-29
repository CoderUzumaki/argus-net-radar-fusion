"""Centralized sequential spherical EKF in [x, vx, y, vy, z, vz] order."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from filterpy.common import Q_discrete_white_noise
from filterpy.kalman import ExtendedKalmanFilter
from scipy.stats import chi2

from src.fusion.associator import associate, residual
from src.fusion.track_manager import TrackManager
from src.simulator.airspace import DEFAULT_SCENARIO
from src.simulator.radar_network import spherical_to_cartesian


@dataclass
class _Track:
    ekf: ExtendedKalmanFilter
    manager: TrackManager | None
    hits: int = 1
    misses: int = 0


@dataclass(frozen=True)
class RadarInnovations:
    mean_distance: float
    unmatched_count: int


def station_scores(scan, scores):
    """Map flat detector output to station-local report order."""
    lengths = [len(r.detections) for r in scan.values()]
    if sum(lengths) != len(scores):
        raise ValueError("Trust scores must follow the scan's observation order")
    return dict(zip(scan, np.split(scores, np.cumsum(lengths)[:-1]), strict=True))


def effective_variance(variance, trust, settings):
    """Diagonal of R_eff; the same scale applies to every spherical channel."""
    return variance / (trust ** settings["gamma"] + settings["epsilon"])


def _initiate(report, radar, variance, velocity_std):
    distance, azimuth, elevation, doppler = report.measurement
    ca, sa = np.cos(azimuth), np.sin(azimuth)
    ce, se = np.cos(elevation), np.sin(elevation)
    unit = np.array([ce * ca, ce * sa, se])
    tangent = np.array([[-sa, ca, 0], [-se * ca, -se * sa, ce]])
    ekf = ExtendedKalmanFilter(dim_x=6, dim_z=4)
    ekf.x = np.empty(6)
    ekf.x[::2] = spherical_to_cartesian((distance, azimuth, elevation), radar.position_m)
    ekf.x[1::2] = radar.velocity_m_s + doppler * unit
    inverse = np.zeros((6, 4))
    inverse[::2, 0] = unit
    inverse[::2, 1:3] = tangent.T * [distance * ce, distance]
    inverse[1::2, 1:3] = tangent.T * [doppler * ce, doppler]
    inverse[1::2, 3] = unit
    ekf.P = (inverse * variance) @ inverse.T
    ekf.P[1::2, 1::2] += velocity_std**2 * (tangent.T @ tangent)
    return ekf


class CentralizedEKF:
    """Predict once per scan, then assimilate stations sequentially."""

    def __init__(self, config_path: Path = DEFAULT_SCENARIO, *, likelihood_assignment=True):
        settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        self.ekf = settings["ekf"]
        self.fusion = settings.get("trust_fusion")
        self.gate = chi2.ppf(self.ekf["gate_probability"], df=4)
        self.tracks = {}
        self.next_id = 0
        self.time_s = None
        self.weighted = None
        self.likelihood_assignment = likelihood_assignment

    def predict(self, time_s):
        if not np.isfinite(time_s) or (self.time_s is not None and time_s <= self.time_s):
            raise ValueError("Each scan needs a finite, strictly increasing timestamp")
        if self.time_s is not None:
            dt = time_s - self.time_s
            transition = np.kron(np.eye(3), [[1, dt], [0, 1]])
            noise = Q_discrete_white_noise(dim=2, dt=dt, block_size=3,
                                           var=self.ekf["acceleration_std_m_s2"]**2)
            for track in self.tracks.values():
                track.ekf.F, track.ekf.Q = transition, noise
                track.ekf.predict()
                track.misses += 1
        self.time_s = time_s

    def prior_innovations(self, scan):
        """Observable association diagnostics before any report in this scan is fused."""
        diagnostics = {}
        for name, radar in scan.items():
            matches = associate(self.tracks, radar, self.gate, likelihood_assignment=self.likelihood_assignment)
            mean = sum(match[-1] for match in matches) / len(matches) if matches else 0.0
            diagnostics[name] = RadarInnovations(mean, len(radar.detections) - len(matches))
        return diagnostics

    def update(self, scan, trust=None, *, diagnostics_needed=False):
        """Assimilate one scan. Validate the whole sidecar before changing any state."""
        tracks, ekf, fusion, gate = self.tracks, self.ekf, self.fusion, self.gate
        weighted = trust is not None
        if self.weighted is not None and weighted != self.weighted:
            raise ValueError("A tracker must use the same trust policy throughout an episode")
        if weighted:
            if fusion is None:
                raise ValueError("Weighted tracking requires trust_fusion settings")
            if trust.keys() != scan.keys():
                raise ValueError("Trust and scan radar rosters must agree")
            trust = {name: np.asarray(values, dtype=float) for name, values in trust.items()}
            for name, scores in trust.items():
                if scores.shape != (len(scan[name].detections),) or not np.all((scores >= 0) & (scores <= 1)):
                    raise ValueError("Expected one finite trust score in [0, 1] per detection")
        self.weighted = weighted
        diagnostics = {}
        for name, radar in scan.items():
            assigned = set()
            distances = []
            variances = [r.variance for r in radar.detections]
            if weighted:
                scores = trust[name]
                variances = [effective_variance(v, t, fusion) for v, t in zip(variances, scores)]
            matches = associate(tracks, radar, gate, likelihood_assignment=self.likelihood_assignment)
            for key, j, (expected, h), distance in matches:
                track = tracks[key]
                track.ekf.update(radar.detections[j].measurement, lambda _: h, lambda _: expected,
                                 R=np.diag(variances[j]), residual=residual)
                track.hits += 1
                track.misses = 0
                if track.manager is not None:
                    track.manager.observe(name, scores[j])
                assigned.add(j)
                distances.append(distance)
            if diagnostics_needed:
                diagnostics[name] = RadarInnovations(
                    sum(distances) / len(distances) if distances else 0.0,
                    len(radar.detections) - len(assigned),
                )
            for j, report in enumerate(radar.detections):
                if j in assigned:
                    continue
                # The birth hypothesis is conditional on this report being genuine.
                # Its sensor resolution sets its initial gate. Using R_eff here gives
                # the least credible births the widest gates onto unrelated aircraft.
                state = _initiate(report, radar, report.variance, ekf["initial_tangential_velocity_std_m_s"])
                manager = TrackManager(fusion) if trust is not None else None
                if manager is not None:
                    manager.observe(name, scores[j])
                tracks[self.next_id] = _Track(state, manager)
                self.next_id += 1
        confirmed = {}
        for key, track in list(tracks.items()):
            if track.manager is None:
                mature = track.hits >= ekf["confirmation_hits"]
                keep = track.misses <= (ekf["max_missed_scans"] if mature else 0)
            else:
                keep = track.manager.finish_scan()
                mature = track.manager.confirmed
            if not keep:
                del tracks[key]
            elif mature:
                confirmed[key] = track.ekf.x.copy()
        return confirmed, diagnostics


def run_filter(scans, times_s, config_path=DEFAULT_SCENARIO, *, trust=None, innovations=None,
               likelihood_assignment=True):
    if len(times_s) != len(scans) or (trust is not None and len(trust) != len(scans)):
        raise ValueError("Expected aligned scans, timestamps and trust")
    tracker = CentralizedEKF(config_path, likelihood_assignment=likelihood_assignment)
    history = []
    for index, (scan, time_s) in enumerate(zip(scans, times_s)):
        tracker.predict(time_s)
        confirmed, diagnostic = tracker.update(scan, None if trust is None else trust[index],
                                               diagnostics_needed=innovations is not None)
        history.append(confirmed)
        if innovations is not None:
            innovations.append(diagnostic)
    return history


def track_scans(scans, times_s, trust, config_path=DEFAULT_SCENARIO):
    return run_filter(scans, times_s, config_path, trust=trust)
