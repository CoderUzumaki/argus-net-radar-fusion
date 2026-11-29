"""Build PyG scan graphs from radar observations and causal EKF diagnostics."""

from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
import torch
from torch_geometric.data import HeteroData
import yaml

from src.baselines.unprotected_ekf import RadarInnovations, track_scans
from src.graph.feature_extractor import FeatureExtractor, ScanFeatures
from src.simulator.airspace import DEFAULT_SCENARIO
from src.simulator.episode_runner import RadarScan


DEFAULT_TRAIN_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "train_stgat.yaml"
OBSERVES = ("radar", "observes", "detection")
ASSOCIATES = ("detection", "associates", "detection")
TEMPORAL = ("detection", "temporal", "detection")
EDGE_DIMS = {OBSERVES: 2, ASSOCIATES: 4, TEMPORAL: 2}


def load_train_config(path: Path = DEFAULT_TRAIN_CONFIG) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


class GraphBuilder:
    def __init__(self, settings: dict | None = None, scenario_path: Path = DEFAULT_SCENARIO):
        settings = load_train_config()["graph"] if settings is None else settings
        scenario = yaml.safe_load(scenario_path.read_text(encoding="utf-8"))
        self.scenario_path = scenario_path
        self.extractor = FeatureExtractor(settings, scenario)
        self.association_gate = settings["association_gate_m"]
        self.position_variance_floor = settings["position_variance_floor_m2"]

    def build_episode(self, scans: list[dict[str, RadarScan]], times_s: np.ndarray) -> list[HeteroData]:
        """Build one graph per scan in station order, starting with an empty EKF state."""
        if scans:
            names = tuple(scans[0])
            if not names or any(scan.keys() != scans[0].keys() for scan in scans):
                raise ValueError("Scans must provide the same radar roster, including stations with no reports")
            scans = [{name: scan[name] for name in names} for scan in scans]
        innovations = []
        track_scans(scans, times_s, self.scenario_path, innovations=innovations)
        previous = None
        graphs = []
        for index, scan in enumerate(scans):
            dt = times_s[index] - times_s[index - 1] if index else None
            lagged = innovations[index - 1] if index else {}
            graph, previous = self.build_scan(scan, innovations[index], lagged, previous, dt)
            graphs.append(graph)
        return graphs

    def build_scan(self, scan, diagnostics, lagged, previous, dt):
        current = self.extractor.extract(scan, diagnostics, lagged, previous, dt)
        return self._build_scan(current, previous, dt), current

    def spatial_scan(self, scan):
        """A W=1 graph with no past reports, filter innovations or temporal edges."""
        empty = dict.fromkeys(scan, RadarInnovations(0.0, 0))
        current = self.extractor.extract(scan, empty, {})
        graph = self._build_scan(current, None, None)
        del graph[TEMPORAL]
        return graph

    def _build_scan(self, current: ScanFeatures, previous: ScanFeatures | None, dt: float | None) -> HeteroData:
        graph = HeteroData()
        graph["radar"].x = torch.from_numpy(current.radar.astype(np.float32))
        positions = current.detection[:, :3]
        count = len(positions)
        rows = np.arange(count)
        self._set_edges(graph, OBSERVES, current.station, rows,
                        np.column_stack((current.variances.sum(axis=1), current.detection[:, 7])))

        distances = cdist(positions, positions)
        source, target = np.where((current.station[:, None] != current.station)
                                  & (distances <= self.association_gate))
        association = np.empty((len(source), EDGE_DIMS[ASSOCIATES]))
        if len(source):
            displacement = positions[source] - positions[target]
            covariance = current.position_covariances[source] + current.position_covariances[target]
            covariance += self.position_variance_floor * np.eye(3)
            white = np.linalg.solve(covariance, displacement[..., None])[..., 0]
            mahalanobis = np.sqrt(np.maximum(np.sum(displacement * white, axis=1), 0.0))
            los = current.detection[:, 4:7]
            doppler = current.detection[:, 3]
            station_velocity = current.station_velocities[current.station]
            radial_velocity = los * doppler[:, None]
            relative_velocity = station_velocity[source] - station_velocity[target]
            forward = np.sum((radial_velocity[source] + relative_velocity) * los[target], axis=1)
            reverse = np.sum((radial_velocity[target] - relative_velocity) * los[source], axis=1)
            association[:] = np.column_stack((distances[source, target], mahalanobis,
                                              np.abs(forward - doppler[target]),
                                              np.abs(reverse - doppler[source])))
        self._set_edges(graph, ASSOCIATES, source, target, association)

        matched = np.flatnonzero(current.previous >= 0)
        prior_rows = current.previous[matched]
        # Carry matched previous detections as context nodes so temporal indices stay
        # valid within each HeteroData. They are excluded from current-scan readouts.
        context, context_rows = np.unique(prior_rows, return_inverse=True)
        detection = current.detection
        temporal = np.empty((0, EDGE_DIMS[TEMPORAL]))
        if len(matched):
            detection = np.concatenate((detection, previous.detection[context]))
            old = previous.detection[prior_rows]
            new = current.detection[matched]
            acceleration = np.abs(new[:, 3] - old[:, 3]) / dt
            # LOS change is the observable angular-rate proxy for heading change.
            left, right = old[:, 4:7], new[:, 4:7]
            angular_rate = np.arctan2(np.linalg.norm(np.cross(left, right), axis=1),
                                     np.sum(left * right, axis=1)) / dt
            temporal = np.column_stack((acceleration, angular_rate))
        graph["detection"].x = torch.from_numpy(detection.astype(np.float32))
        graph["detection"].is_current = torch.arange(len(detection)) < count
        self._set_edges(graph, TEMPORAL, count + context_rows, matched, temporal)
        graph[TEMPORAL].previous_rows = torch.from_numpy(prior_rows)
        return graph

    @staticmethod
    def _set_edges(graph, relation, source, target, features):
        graph[relation].edge_index = torch.from_numpy(np.stack((source, target)).astype(np.int64))
        graph[relation].edge_attr = torch.from_numpy(features.astype(np.float32))
