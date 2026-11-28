"""Seeded, level-flight civil traffic in a rectangular local Cartesian frame."""

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import yaml
from stonesoup.models.transition.linear import (
    CombinedLinearGaussianTransitionModel,
    ConstantVelocity,
    KnownTurnRate,
)


DEFAULT_SCENARIO = Path(__file__).resolve().parents[2] / "configs" / "sim_scenario.yaml"


@dataclass(frozen=True)
class Trajectory:
    profile: str
    rcs_m2: float
    # Rows are scans. Columns follow Stone Soup's x, vx, y, vy, z, vz order (SI).
    states: NDArray[np.float64]


def generate_trajectories(
    seed: int | None = None, config_path: Path = DEFAULT_SCENARIO
) -> list[Trajectory]:
    """Generate at least one aircraft of each configured type per episode."""
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    extent = np.asarray(config["airspace"]["extent_m"], dtype=float)
    scans = config["scan"]["count"]
    interval = timedelta(seconds=config["scan"]["interval_s"])
    profiles = config["traffic"]["profiles"]
    low, high = config["traffic"]["count_range"]
    if not profiles or not len(profiles) <= low <= high:
        raise ValueError("Aircraft count must accommodate all configured profiles")
    if scans < 1 or interval.total_seconds() <= 0 or extent.shape != (3,) or np.any(extent <= 0):
        raise ValueError("Scan count, sample interval and three airspace dimensions must be positive")

    rng = np.random.default_rng(seed)
    count = rng.integers(low, high + 1)
    names = list(profiles) + rng.choice(list(profiles), size=count - len(profiles)).tolist()
    rng.shuffle(names)
    trajectories = []
    for name in names:
        profile = profiles[name]
        speed = profile["speed_m_s"]
        altitude = profile["altitude_m"]
        if not 0 <= altitude <= extent[2] or speed <= 0 or profile["rcs_m2"] <= 0:
            raise ValueError(f"Invalid altitude, speed or RCS for {name}")
        heading = rng.uniform(-np.pi, np.pi)
        rate = np.deg2rad(profile["turn_deg_s"]) * rng.choice([-1, 1])
        if rate:
            horizontal = [KnownTurnRate(np.zeros(2), rate)]
        else:
            horizontal = [ConstantVelocity(0), ConstantVelocity(0)]
        model = CombinedLinearGaussianTransitionModel([*horizontal, ConstantVelocity(0)])
        step = np.asarray(model.matrix(time_interval=interval))
        states = np.empty((scans, 6))
        states[0] = [0, speed * np.cos(heading), 0, speed * np.sin(heading), altitude, 0]
        for scan in range(1, scans):
            states[scan] = step @ states[scan - 1]

        # Place the entire path inside the sector without clipping its motion.
        xy = states[:, :4:2]
        lower, upper = -xy.min(axis=0), extent[:2] - xy.max(axis=0)
        if np.any(lower > upper):
            raise ValueError(f"The configured sector cannot contain the {name} trajectory")
        xy += rng.uniform(lower, upper)
        trajectories.append(Trajectory(name, profile["rcs_m2"], states))
    return trajectories
