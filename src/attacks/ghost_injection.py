"""Inject one synthetic aircraft trajectory into adjacent simulated stations."""

from itertools import combinations

import numpy as np

from src.simulator.episode_runner import Detection
from src.simulator.radar_network import relative_snr

from .base_attack import BaseAttack, EpisodeClass, project


class GhostInjection(BaseAttack):
    episode_class = EpisodeClass.GhostInjection

    def edits(self, clean, sources, window, rng):
        config = self.settings["ghost_injection"]
        stations = tuple(clean.scans[window.start])
        low, high = config["radar_count_range"]
        velocity = np.asarray(config["velocity_m_s"], dtype=float)
        jitter = np.asarray(config["start_jitter_m"], dtype=float)
        position = config["start_position_m"] + rng.uniform(-jitter, jitter)
        start_time = clean.times_s[window.start]
        limits = np.deg2rad(self.radar["elevation_limits_deg"])

        projections = []
        for i in window:
            point = position + (clean.times_s[i] - start_time) * velocity
            projections.append({name: project(point, velocity, station)
                                for name, station in clean.scans[i].items()})

        def covers(name):
            return all(0 < scan[name][0] <= self.radar["max_range_m"]
                       and limits[0] <= scan[name][2] <= limits[1] for scan in projections)

        covered = tuple(name for name in stations if covers(name))
        visible = tuple(name for name in covered if all(
            self.radar["snr_calibration"] * relative_snr(config["rcs_m2"], scan[name][0])
            >= self.radar["min_snr"] for scan in projections
        ))
        adjacent = {frozenset((left, right)) for left, right in combinations(visible, 2) if all(
            np.linalg.norm(clean.scans[i][left].position_m - clean.scans[i][right].position_m)
            <= config["max_station_separation_m"] for i in window
        )}
        groups = {count: [group for group in combinations(visible, count)
                          if all(frozenset(pair) in adjacent for pair in combinations(group, 2))]
                  for count in range(low, min(high, len(covered) - 1) + 1)}
        counts = [count for count, candidates in groups.items() if candidates]
        if not counts:
            raise ValueError("The ghost path needs adjacent reporting stations and overlapping honest coverage")
        candidates = groups[rng.choice(counts)]
        selected = candidates[rng.integers(len(candidates))]

        for scan in projections:
            edits = {}
            for name in selected:
                expected = scan[name]
                gain = self.radar["snr_calibration"] * relative_snr(1.0, expected[0])
                # Swerling I conditional on each station detecting the shared trajectory.
                effective_rcs = self.radar["min_snr"] / gain + rng.exponential(config["rcs_m2"])
                snr = gain * effective_rcs
                variance = self.variance(snr)
                measurement = rng.normal(expected, np.sqrt(variance))
                measurement[1] = (measurement[1] + np.pi) % (2 * np.pi) - np.pi
                edits[name] = [(None, Detection(measurement, variance, snr))]
            yield edits
