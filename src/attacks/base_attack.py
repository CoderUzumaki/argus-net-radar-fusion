"""Offline anomaly transforms and their supervision sidecar."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from enum import IntEnum
from collections.abc import Iterator
from itertools import combinations
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.simulator.episode_runner import Detection, DetectionSources, Episode, RadarScan
from src.simulator.radar_network import cartesian_to_spherical, range_rate


DEFAULT_ATTACKS = Path(__file__).resolve().parents[2] / "configs" / "attacks.yaml"


class EpisodeClass(IntEnum):
    Normal = 0
    GhostInjection = 1
    SyncRGPO = 2
    NodeCollusion = 3


@dataclass(frozen=True)
class LabeledEpisode:
    episode: Episode
    episode_class: EpisodeClass
    # Columns follow the order of stations in each scan.
    per_radar_trust_gt: NDArray[np.float64]
    # Within each scan and station the labels follow the order of detections.
    per_detection_trust_gt: list[dict[str, NDArray[np.float64]]]


# A report index identifies which return to replace. None inserts a new return.
ReportEdits = dict[str, list[tuple[int | None, Detection]]]


def active_indices(settings: dict, scan_count: int) -> range:
    first, last = settings["active_scans"]
    if not 1 <= first <= last <= scan_count:
        raise ValueError("The active scan window must lie inside the episode")
    return range(first - 1, last)


def shared_aircraft(sources: DetectionSources, window: range, rng):
    """Yield station pairs and their common observed aircraft at each active scan."""
    observed = [{name: set(indices) - {None} for name, indices in sources[i].items()}
                for i in window]
    pairs = list(combinations(observed[0], 2))
    rng.shuffle(pairs)
    for left, right in pairs:
        yield (left, right), [scan[left] & scan[right] for scan in observed]


def project(position, velocity, station: RadarScan) -> NDArray[np.float64]:
    polar = cartesian_to_spherical(position, station.position_m)
    doppler = range_rate(position - station.position_m, velocity - station.velocity_m_s)
    return np.array([*polar, doppler])


class BaseAttack(ABC):
    episode_class: EpisodeClass

    def __init__(self, settings: dict, radar: dict):
        self.settings = settings
        self.radar = radar
        self.floor_variance = np.square(radar["noise_floor_std"])
        self.noise_variance = np.square(radar["unit_snr_std"])

    def variance(self, snr: float) -> NDArray[np.float64]:
        return self.floor_variance + self.noise_variance / snr

    def apply(self, clean: Episode, sources: DetectionSources, seed: int) -> LabeledEpisode:
        """Apply edits only inside the configured scan window without changing the input episode."""
        window = active_indices(self.settings, len(clean.scans))
        rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
        scans = [scan.copy() for scan in clean.scans]
        station_indices = {name: i for i, name in enumerate(scans[0])}
        radar_trust = np.ones((len(scans), len(station_indices)))
        detection_trust = [{name: np.ones(len(station.detections)) for name, station in scan.items()}
                           for scan in scans]

        for i, edits in zip(window, self.edits(clean, sources, window, rng), strict=True):
            # A station can participate even if it missed the intended target at this scan.
            for name, reports in edits.items():
                radar_trust[i, station_indices[name]] = 0.0
                station = scans[i][name]
                detections = station.detections.copy()
                trust = detection_trust[i][name].tolist()
                for index, detection in reports:
                    if index is None:
                        insertion = int(rng.integers(len(detections) + 1))
                        detections.insert(insertion, detection)
                        trust.insert(insertion, 0.0)
                    else:
                        detections[index] = detection
                        trust[index] = 0.0
                scans[i][name] = replace(station, detections=detections)
                detection_trust[i][name] = np.asarray(trust, dtype=float)

        return LabeledEpisode(replace(clean, scans=scans), self.episode_class, radar_trust,
                              detection_trust)

    @abstractmethod
    def edits(self, clean: Episode, sources: DetectionSources, window: range,
              rng: np.random.Generator) -> Iterator[ReportEdits]:
        """Yield one station-to-edits mapping per active scan, in chronological order."""


class Normal(BaseAttack):
    episode_class = EpisodeClass.Normal

    def edits(self, clean, sources, window, rng):
        for _ in window:
            yield {}
