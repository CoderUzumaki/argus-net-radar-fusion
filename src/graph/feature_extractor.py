"""Project observed polar reports into graph features without supervision."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from src.baselines.unprotected_ekf import RadarInnovations
from src.simulator.episode_runner import RadarScan


RADAR_DIM = 6
DETECTION_DIM = 10


@dataclass
class ScanFeatures:
    radar: np.ndarray
    detection: np.ndarray
    station: np.ndarray
    station_velocities: np.ndarray
    ranges: np.ndarray
    variances: np.ndarray
    position_covariances: np.ndarray
    previous: np.ndarray


class FeatureExtractor:
    def __init__(self, settings: dict, scenario: dict):
        coverage = scenario["radar"]
        self.extent = np.asarray(scenario["airspace"]["extent_m"])
        self.calibration = coverage["snr_calibration"]
        low, high = np.deg2rad(coverage["elevation_limits_deg"])
        volume = 2 * np.pi / 3 * coverage["max_range_m"] ** 3 * (np.sin(high) - np.sin(low))
        self.density_scale = settings["clutter_density_volume_m3"] / volume
        self.speed_limit = settings["temporal_speed_limit_m_s"]
        self.position_margin = settings["temporal_position_margin_m"]

    def extract(
        self,
        scan: dict[str, RadarScan],
        innovations: dict[str, RadarInnovations],
        previous_innovations: dict[str, RadarInnovations],
        previous: ScanFeatures | None = None,
        dt: float | None = None,
    ) -> ScanFeatures:
        counts = np.asarray([len(radar.detections) for radar in scan.values()], dtype=np.int64)
        origins = np.asarray([radar.position_m for radar in scan.values()])
        velocities = np.asarray([radar.velocity_m_s for radar in scan.values()])
        lagged_innovation = [previous_innovations[name].mean_distance if name in previous_innovations
                             else 0.0 for name in scan]
        clutter_density = [innovations[name].unmatched_count * self.density_scale for name in scan]
        radar_x = np.column_stack((origins / self.extent, counts, lagged_innovation, clutter_density))
        station = np.repeat(np.arange(len(scan)), counts)
        reports = [report for radar in scan.values() for report in radar.detections]
        ranges, azimuth, elevation, doppler = np.asarray([r.measurement for r in reports]).reshape(-1, 4).T
        variances = np.asarray([r.variance for r in reports]).reshape(-1, 4)
        snr = np.asarray([r.snr for r in reports])

        ca, sa = np.cos(azimuth), np.sin(azimuth)
        ce, se = np.cos(elevation), np.sin(elevation)
        los = np.column_stack((ce * ca, ce * sa, se))
        positions = origins[station] + ranges[:, None] * los
        rcs = snr * ranges ** 4 / self.calibration
        # Jacobian of the inverse position measurement [range, azimuth, elevation].
        az_derivative = (ranges * ce)[:, None] * np.column_stack((-sa, ca, np.zeros_like(sa)))
        el_derivative = ranges[:, None] * np.column_stack((-se * ca, -se * sa, ce))
        jacobian = np.stack((los, az_derivative, el_derivative), axis=-1)
        covariances = (jacobian * variances[:, None, :3]) @ jacobian.transpose(0, 2, 1)

        nearest = np.full(len(reports), -1, dtype=np.int64)
        residual = np.zeros(len(reports))
        if previous is not None and len(previous.ranges) and len(ranges):
            # For each station choose the nearest range among kinematically plausible reports.
            eligible = (station[:, None] == previous.station) & (
                cdist(positions, previous.detection[:, :3]) <= self.speed_limit * dt + self.position_margin
            )
            distances = np.where(eligible, np.abs(ranges[:, None] - previous.ranges), np.inf)
            has_match = eligible.any(axis=1)
            nearest[has_match] = distances[has_match].argmin(axis=1)
            range_rate = (ranges[has_match] - previous.ranges[nearest[has_match]]) / dt
            residual[has_match] = np.abs(range_rate - doppler[has_match])

        return ScanFeatures(
            radar_x, np.column_stack((positions, doppler, los, snr, rcs, residual)),
            station, velocities, ranges, variances, covariances, nearest,
        )
