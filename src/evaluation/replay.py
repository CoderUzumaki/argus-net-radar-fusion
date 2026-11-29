"""Shared closed-loop inference and held-out replays for the benchmarks and views."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from src.attacks import EpisodeClass, apply_attack
from src.attacks.base_attack import DEFAULT_ATTACKS
from src.baselines import geometric_consensus, unprotected_ekf
from src.evaluation.metrics import tracking_errors
from src.fusion import trust_ekf
from src.graph.dataset import read_observations, split_episodes
from src.graph.graph_builder import GraphBuilder, OBSERVES, load_train_config
from src.models.explainer import extract_attention
from src.models.st_gat import STGAT
from src.simulator.airspace import DEFAULT_SCENARIO, Trajectory
from src.simulator.episode_runner import Episode, run_episode_with_sources

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "data/checkpoints/stgat_best.pt"
UNPROTECTED = "Unprotected EKF"
CONSENSUS = "Geometric Consensus"
FUSION = "ST-GAT Trust Fusion"


def test_partition():
    return split_episodes(ROOT / "data/raw_episodes", load_train_config()["dataset"])["test"]


def scenario_replay_paths():
    """Select one held-out replay per scenario, using the bundled demos on Cloud."""
    if not any(path.is_file() for path in (ROOT / "data/raw_episodes").glob("*.npz")):
        return {scenario.name: ROOT / "data/demo_episodes" / f"{scenario.name}.npz"
                for scenario in EpisodeClass}

    paths = {}
    for episode in test_partition():
        paths.setdefault(EpisodeClass(episode.episode_class).name, episode.path)
    return paths


def load_model(checkpoint=CHECKPOINT):
    config = load_train_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(config["training"]["cpu_threads"])
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if saved["config"]["graph"] != config["graph"]:
        raise ValueError("Checkpoint graph settings differ from the replay configuration")
    model = STGAT(saved["config"]["model"])
    model.load_state_dict(saved["model_state_dict"])
    return model.to(device).eval()


@dataclass
class Frame:
    tracks: dict
    probabilities: np.ndarray
    radar_trust: np.ndarray
    detection_trust: np.ndarray
    graph: object


@torch.inference_mode()
def fusion_frames(scans, times, model, builder, device):
    """Predict from this filter's own prior, then update using report trust."""
    tracker = trust_ekf.CentralizedEKF()
    previous = None
    lagged, summaries = {}, []
    for i, (scan, time_s) in enumerate(zip(scans, times, strict=True)):
        tracker.predict(time_s)
        dt = time_s - times[i - 1] if i else None
        graph, previous = builder.build_scan(scan, tracker.prior_innovations(scan), lagged, previous, dt)
        (classes, radar, detections), summaries = model.predict_scan(graph.to(device), summaries)
        scores = detections.sigmoid().cpu().numpy()
        tracks, lagged = tracker.update(scan, trust_ekf.station_scores(scan, scores), diagnostics_needed=True)
        yield Frame(tracks, classes.softmax(-1)[0].cpu().numpy(), radar.sigmoid().cpu().numpy(), scores, graph)


def stress_settings(settings, level):
    """Scale the existing offline simulator's RCS, drag acceleration and translation."""
    return {**settings,
            "ghost_injection": {**settings["ghost_injection"],
                                "rcs_m2": settings["ghost_injection"]["rcs_m2"] * level},
            "sync_rgpo": {**settings["sync_rgpo"], "drag_acceleration_m_s2":
                          settings["sync_rgpo"]["drag_acceleration_m_s2"] * level},
            "node_collusion": {**settings["node_collusion"], "spatial_bias_m":
                               np.asarray(settings["node_collusion"]["spatial_bias_m"]) * level}}


def read_episode(path, severity=1.0):
    settings = yaml.safe_load(DEFAULT_ATTACKS.read_text(encoding="utf-8"))
    with np.load(path, allow_pickle=False) as data:
        label = EpisodeClass(int(data["episode_class"]))
        seed = int(data["seed"])
        bounds = tuple(map(int, data["evaluation_scan_bounds"]))
        if severity == 1.0 or label == EpisodeClass.Normal:
            scans, times, _ = read_observations(data)
            truth = [Trajectory("", 0., states) for states in data["truth_states"].transpose(1, 0, 2)]
            return Episode(times, truth, scans), data["per_radar_trust_gt"], bounds
    clean, sources = run_episode_with_sources(seed)
    radar = yaml.safe_load(DEFAULT_SCENARIO.read_text(encoding="utf-8"))["radar"]
    labeled = apply_attack(clean, sources, label, seed, stress_settings(settings, severity), radar)
    return labeled.episode, labeled.per_radar_trust_gt, tuple(settings["active_scans"])


@dataclass
class Replay:
    names: tuple
    bounds: tuple
    radar_labels: np.ndarray
    truth: np.ndarray
    stations: np.ndarray
    detections: list
    owners: list
    radar_trust: np.ndarray
    detection_trust: list
    probabilities: np.ndarray
    tracks: dict
    ospa: dict
    attention: dict


def ospa_series(episode, tracks):
    settings = yaml.safe_load(DEFAULT_ATTACKS.read_text(encoding="utf-8"))["evaluation"]
    return np.array([tracking_errors(episode.truth, tracks, range(i, i + 1), **settings).mean_ospa_m
                     for i in range(len(tracks))])


def compare_filters(episode, model, observe=None):
    builder = GraphBuilder()
    scans, times = episode.scans, episode.times_s
    tracks = {UNPROTECTED: unprotected_ekf.track_scans(scans, times, likelihood_assignment=True), FUSION: []}
    for i, frame in enumerate(fusion_frames(scans, times, model, builder, model.radar_scales.device)):
        tracks[FUSION].append(frame.tracks)
        if observe is not None:
            observe(i, frame)
    return tracks


def replay(path, model, severity=1.0, *, paper=False):
    episode, labels, bounds = read_episode(path, severity)
    stations, detections, owners, radar, reports, probabilities = [], [], [], [], [], []
    attention = {}
    middle = (sum(bounds) // 2) - 1

    def observe(i, frame):
        graph = frame.graph
        station, rows = graph[OBSERVES].edge_index.cpu().numpy()
        owners.append(station)
        detections.append(graph["detection"].x[:len(rows), :3].cpu().numpy())
        stations.append([r.position_m for r in episode.scans[i].values()])
        radar.append(frame.radar_trust)
        reports.append(frame.detection_trust)
        probabilities.append(frame.probabilities)
        if paper and i == middle:
            for relation, edge in extract_attention(model, graph)[-1].items():
                attention[relation] = (edge.edge_index.numpy(), edge.coefficients.mean(1).numpy())

    tracks = compare_filters(episode, model, observe)
    if paper:
        builder = GraphBuilder()
        spatial = [builder.spatial_scan(scan) for scan in episode.scans]
        tracks[CONSENSUS], _, _ = geometric_consensus.track_scans(
            episode.scans, episode.times_s, spatial, load_train_config()["baselines"])
    return Replay(tuple(episode.scans[0]), bounds, labels, np.stack([a.states[:, ::2] for a in episode.truth]),
                  np.array(stations), detections, owners, np.stack(radar), reports, np.stack(probabilities),
                  tracks, {name: ospa_series(episode, history) for name, history in tracks.items()}, attention)


def track_paths(history):
    """Group consecutive confirmed positions by track identity."""
    paths = {}
    for scan, tracks in enumerate(history):
        for key, state in tracks.items():
            paths.setdefault(key, []).append((scan, state[::2]))
    for key, samples in paths.items():
        indices, positions = zip(*samples)
        for segment in np.split(np.arange(len(samples)), np.flatnonzero(np.diff(indices) != 1) + 1):
            yield key, np.asarray(positions)[segment]


def station_layout(owners, count):
    """Arrange stations in a ring, with each report next to its reporting station."""
    angle = np.arange(count) * 2 * np.pi / count
    centers = np.column_stack((np.cos(angle), np.sin(angle)))
    points = np.empty((len(owners), 2))
    for i, center in enumerate(centers):
        mask = owners == i
        theta = np.linspace(0, 2 * np.pi, mask.sum(), endpoint=False)
        points[mask] = center + .32 * np.column_stack((np.cos(theta), np.sin(theta)))
    return centers, points
