"""Generate a clean civil surveillance episode and score the centralized tracker."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import yaml

from .airspace import DEFAULT_SCENARIO, Trajectory, generate_trajectories
from .radar_network import cartesian_to_spherical, range_rate, relative_snr


@dataclass(frozen=True)
class Detection:
    """Observed [range, azimuth, elevation, radial Doppler] in m, rad, rad, m/s."""

    measurement: NDArray[np.float64]
    variance: NDArray[np.float64]  # Diagonal of the report's noise covariance
    snr: float  # Linear received signal-to-noise ratio


@dataclass(frozen=True)
class RadarScan:
    position_m: NDArray[np.float64]
    velocity_m_s: NDArray[np.float64]
    detections: list[Detection]


@dataclass(frozen=True)
class Episode:
    times_s: NDArray[np.float64]
    truth: list[Trajectory]
    scans: list[dict[str, RadarScan]]  # One mapping from station name to reports per scan


DetectionSources = list[dict[str, list[int | None]]]


def _observe(states, origin, velocity, radar, elevation_limits, floor_var, noise_var, rng):
    reports = []
    for aircraft, (state, mean_rcs) in enumerate(states):
        position = state[::2]
        distance, azimuth, elevation = cartesian_to_spherical(position, origin)
        if not (0 < distance <= radar["max_range_m"]
                and elevation_limits[0] <= elevation <= elevation_limits[1]):
            continue
        # Swerling I: a new effective RCS for each independent radar look.
        snr = radar["snr_calibration"] * relative_snr(rng.exponential(mean_rcs), distance)
        if snr < radar["min_snr"]:
            continue
        variance = floor_var + noise_var / snr
        doppler = range_rate(position - origin, state[1::2] - velocity)
        z = rng.normal([distance, azimuth, elevation, doppler], np.sqrt(variance))
        if z[0] <= 0:
            continue
        z[1] = (z[1] + np.pi) % (2 * np.pi) - np.pi
        reports.append((Detection(z, variance, snr), aircraft))

    for _ in range(rng.poisson(radar["clutter_mean_per_scan"])):
        # Uniform in the covered volume (r³ and sin(elevation) are uniform).
        limit = radar["clutter_doppler_limit_m_s"]
        z = np.array([
            radar["max_range_m"] * np.cbrt(rng.random()),
            rng.uniform(-np.pi, np.pi),
            np.arcsin(rng.uniform(*np.sin(elevation_limits))),
            rng.uniform(-limit, limit),
        ])
        snr = radar["min_snr"] + rng.exponential()
        reports.append((Detection(z, floor_var + noise_var / snr, snr), None))
    rng.shuffle(reports)
    return RadarScan(origin, velocity, [report for report, _ in reports]), [source for _, source in reports]


def run_episode(seed: int | None = None, config_path: Path = DEFAULT_SCENARIO) -> Episode:
    """Return seeded truth and shuffled, unlabeled observations at each scan time."""
    episode, _ = run_episode_with_sources(seed, config_path)
    return episode


def run_episode_with_sources(
    seed: int | None = None, config_path: Path = DEFAULT_SCENARIO,
) -> tuple[Episode, DetectionSources]:
    """Return the clean episode and simulation-only source indices, including None for clutter."""
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    seed = config["episode_seed"] if seed is None else seed
    truth = generate_trajectories(seed, config_path)
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    times = np.arange(config["scan"]["count"]) * config["scan"]["interval_s"]
    radar = config["radar"]
    elevation_limits = np.deg2rad(radar["elevation_limits_deg"])
    floor_var = np.square(radar["noise_floor_std"])
    noise_var = np.square(radar["unit_snr_std"])
    scans = []
    sources = []
    for index, time_s in enumerate(times):
        states = [(path.states[index], path.rcs_m2) for path in truth]
        scan = {}
        source_scan = {}
        for name, station in radar["stations"].items():
            velocity = np.asarray(station["velocity_m_s"], dtype=float)
            origin = np.asarray(station["position_m"]) + time_s * velocity
            scan[name], source_scan[name] = _observe(
                states, origin, velocity, radar, elevation_limits, floor_var, noise_var, rng,
            )
        scans.append(scan)
        sources.append(source_scan)
    return Episode(times, truth, scans), sources


def position_rmse(truth: list[Trajectory], estimates: list[dict]) -> float:
    """Full-episode 3D RMSE in metres. Match IDs once and require complete tracks."""
    positions = np.stack([path.states[:, ::2] for path in truth], axis=1)
    if len(estimates) != len(positions) or not estimates:
        raise ValueError("Expected one estimate set per scan")
    ids = list(estimates[0])
    if len(ids) != len(truth) or any(scan.keys() != estimates[0].keys() for scan in estimates):
        raise ValueError("Clean benchmark requires one persistent track per aircraft at every scan")
    tracked = np.array([[scan[key][::2] for key in ids] for scan in estimates])
    aircraft, tracks = linear_sum_assignment(cdist(positions[0], tracked[0], "sqeuclidean"))
    error = tracked[:, tracks] - positions[:, aircraft]
    return float(np.sqrt(np.mean(np.sum(error**2, axis=-1))))


def main() -> None:
    from src.baselines.unprotected_ekf import track_scans

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="Override the scenario's episode seed")
    parser.add_argument("--config", type=Path, default=DEFAULT_SCENARIO)
    args = parser.parse_args()
    episode = run_episode(args.seed, args.config)
    tracks = track_scans(episode.scans, episode.times_s, args.config)
    print(f"3D Position RMSE: {position_rmse(episode.truth, tracks):.2f} m")


if __name__ == "__main__":
    main()
