"""Phase 4 regression tests for feedback, lifecycle, ablations and benchmark metrics."""

from dataclasses import replace
from pathlib import Path
import runpy

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch
import yaml

from src.attacks.base_attack import EpisodeClass, LabeledEpisode, project
from src.baselines.single_radar_cnn import SingleRadarCNN
from src.baselines.static_gat import StaticGAT
from src.evaluation.metrics import time_to_detect, tracking_errors, trust_metrics
from src.fusion.associator import gated_assignment
from src.fusion.track_manager import TrackManager
from src.fusion.trust_ekf import CentralizedEKF, effective_variance, track_scans
from src.graph.dataset import EpisodeInfo
from src.graph.graph_builder import GraphBuilder, TEMPORAL, load_train_config
from src.models.st_gat import STGAT
from src.simulator.airspace import DEFAULT_SCENARIO, Trajectory
from src.simulator.episode_runner import Detection, RadarScan, run_episode


@pytest.fixture(scope="module")
def episode():
    return run_episode(11)


def test_cardinality_precedes_minimum_cost():
    costs = np.array([[0.01, 8, np.inf], [8, np.inf, np.inf], [np.inf, 1, 9]])
    assert set(gated_assignment(costs, 10)) == {(0, 1), (1, 0), (2, 2)}


def test_large_uncertainty_does_not_win_a_matching_report():
    from src.fusion.associator import associate

    r = RadarScan(np.zeros(3), np.zeros(3), [])
    report = Detection(np.array([10000., 0, 0, 0]), np.array([100., 1e-6, 1e-6, 1]), 50)
    tracker = CentralizedEKF()
    tracker.update({"a": replace(r, detections=[report, report])})
    tracker.tracks[0].ekf.P *= 100
    observation = replace(report, measurement=report.measurement + [8, 0, 0, 0])
    matches = associate(tracker.tracks, replace(r, detections=[observation]), tracker.gate)
    assert [match[0] for match in matches] == [1]


def test_trust_inflation_suppresses_range_gain_and_state_response():
    station = RadarScan(np.zeros(3), np.zeros(3), [])
    report = Detection(np.array([1e4, 0, 0, 0]), np.array([100, 1e-6, 1e-6, 1]), 50.0)
    initial = replace(station, detections=[report])
    spoof = replace(station, detections=[replace(report, measurement=report.measurement + [10, 0, 0, 0])])
    results = []
    for tau in (1, 0.05):
        tracker = CentralizedEKF()
        tracker.predict(0)
        tracker.update({"a": initial}, {"a": [1]})
        tracker.update({"b": spoof}, {"b": [tau]})
        ekf = tracker.tracks[0].ekf
        assert len(tracker.tracks) == 1
        results.append((ekf.K[0, 0], ekf.x[0] - 1e4))
    np.testing.assert_allclose(effective_variance(report.variance, 0.05, tracker.fusion),
                               report.variance / 0.0035)
    assert 0 < results[1][0] < 0.004
    assert 0 < results[1][1] < results[0][1] / 100


def test_consistent_two_radar_ghost_fails_confirmation():
    scans, trust = [], []
    for i in range(6):
        scan, scores = {}, {}
        for name, origin in (("a", [0, 0, 0]), ("b", [3000, 5000, 0])):
            radar = RadarScan(np.array(origin), np.zeros(3), [])
            reports = []
            for start in ([14000, 12000, 3000], [28000, 36000, 6000]):
                velocity = np.array([50, -20, 0])
                z = project(start + i * velocity, velocity, radar)
                reports.append(Detection(z, np.array([100, 1e-6, 1e-6, 1]), 50))
            scan[name] = replace(radar, detections=reports)
            scores[name] = [0.95, 0.05]
        scans.append(scan)
        trust.append(scores)
    history = track_scans(scans, np.arange(len(scans)), trust)
    assert list(map(len, history)) == [0, 0, 1, 1, 1, 1]
    for i, scan in enumerate(history[2:], start=2):
        state, = scan.values()
        np.testing.assert_allclose(state[::2], [14000 + i * 50, 12000 - i * 20, 3000], atol=1)


def test_manager_requires_distinct_radars_and_deletes_unsupported_tracks():
    config = yaml.safe_load(DEFAULT_SCENARIO.read_text())["trust_fusion"]
    manager = TrackManager(config)
    for _ in range(5):
        manager.observe("a", 1)
        assert manager.finish_scan() and not manager.confirmed
    manager.observe("b", 0.2)
    assert manager.finish_scan() and manager.confirmed
    for _ in range(config["max_missed_scans"]):
        manager.observe("a", 0.05)
        assert manager.finish_scan()
    assert not manager.finish_scan()


def test_partial_support_accumulates_for_an_established_track():
    config = yaml.safe_load(DEFAULT_SCENARIO.read_text())["trust_fusion"]
    manager = TrackManager(config, confirmed=True)
    for _ in range(10):
        manager.observe("a", 0.15)
        assert manager.finish_scan()


def test_malformed_trust_leaves_scan_unassimilated(episode):
    scan = episode.scans[0]
    scores = {name: np.ones(len(r.detections)) for name, r in scan.items()}
    scores[list(scan)[-1]] = [np.nan]
    tracker = CentralizedEKF()
    with pytest.raises(ValueError, match="finite trust score"):
        tracker.update(scan, scores)
    assert not tracker.tracks and tracker.next_id == 0


def test_metrics_count_duplicate_tracks_velocity_and_censored_delays():
    truth = [Trajectory("", 0, np.array([[0., 1, 0, 2, 0, 3]]))]
    tracks = [{0: np.array([1, 4, 0, 6, 0, 3]), 1: np.full(6, 10)}]
    result = tracking_errors(truth, tracks, range(1), 2, 500)
    assert result.velocity_rmse_m_s == 5
    assert result.false_track_rate_pct == 50
    empty_airspace = tracking_errors([], tracks, range(1), 2, 500)
    assert empty_airspace.false_track_rate_pct == 100 and empty_airspace.mean_ospa_m == 500
    assert np.isnan(empty_airspace.all_track_position_rmse_m)
    assert time_to_detect([1, 0, 0, 1], 2, 4) == 2
    assert time_to_detect([0, 1], 2, 2) == 0
    assert time_to_detect([1, 0, 0, 1], 2, 3) is None
    assert trust_metrics(np.array([1, 0]), np.array([0.9, 0.1])) == (1, 1, 1)


def test_baseline_classification_and_trust_supervision_intervals(tmp_path, episode):
    scripts = Path(__file__).parents[1] / "scripts"
    save = runpy.run_path(str(scripts / "01_generate_dataset.py"))["_save_episode"]
    example = runpy.run_path(str(scripts / "03_run_benchmarks.py"))["training_example"]
    label = EpisodeClass.NodeCollusion
    radar = np.ones((len(episode.scans), len(episode.scans[0])))
    reports = [{name: np.ones(len(r.detections)) for name, r in scan.items()} for scan in episode.scans]
    path = tmp_path / "episode.npz"
    save(path, LabeledEpisode(episode, label, radar, reports), 11, "train", [16, 45])
    graphs, active, classes, stations, detections = example(EpisodeInfo(path, label, len(radar)), GraphBuilder())
    assert active == slice(15, 45) and classes.tolist() == [label] * 30
    assert graphs.num_graphs == len(episode.scans) and stations.numel() == radar.size
    assert detections.numel() == sum(len(a) for scan in reports for a in scan.values())


@torch.inference_mode()
def test_streaming_stgat_matches_checkpoint_window_path(episode):
    config = load_train_config()
    model = STGAT(config["model"]).eval()
    w = model.window_size
    graphs = GraphBuilder().build_episode(episode.scans[:w + 1], episode.times_s[:w + 1])
    history = []
    for i, graph in enumerate(graphs):
        online, history = model.predict_scan(graph, history)
        if i >= w - 1:
            offline = model(graphs[i - w + 1:i + 1])
            for left, right in zip(online, (offline.attack_logits, offline.radar_logits, offline.detection_logits)):
                torch.testing.assert_close(left, right)


@torch.inference_mode()
def test_local_cnn_is_causal_and_insulated_from_other_stations(episode):
    config = load_train_config()
    builder = GraphBuilder()
    cnn = SingleRadarCNN(config).eval()
    scans = episode.scans[:6]
    graphs = [builder.spatial_scan(scan) for scan in scans]
    assert all(TEMPORAL not in g.edge_types for g in graphs)
    assert not any(isinstance(m, torch.nn.GRU) for m in StaticGAT(config).modules())
    _, expected, _ = cnn(Batch.from_data_list(graphs))
    altered = []
    for i, scan in enumerate(scans):
        altered.append({name: replace(r, detections=[]) if j or i == len(scans) - 1 else r
                        for j, (name, r) in enumerate(scan.items())})
    _, observed, _ = cnn(Batch.from_data_list([builder.spatial_scan(scan) for scan in altered]))
    radars = len(scans[0])
    torch.testing.assert_close(expected.reshape(-1, radars)[:-1, 0], observed.reshape(-1, radars)[:-1, 0])


def test_all_five_trackers_return_aligned_finite_outputs(episode):
    benchmark = runpy.run_path(str(Path(__file__).parents[1] / "scripts/03_run_benchmarks.py"))
    config = load_train_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {name: cls(config).to(device).eval() for name, cls in benchmark["BASELINES"].items()}
    models["stgat"] = STGAT().to(device).eval()
    scans, times = episode.scans[:18], episode.times_s[:18]
    results = benchmark["evaluate_methods"](scans, times, models, GraphBuilder(), config, device)
    assert len(results) == 5
    for p in results:
        assert len(p.tracks) == len(scans)
        assert p.radar.shape == (len(scans), len(scans[0]))
        assert p.reports.shape == (sum(len(r.detections) for scan in scans for r in scan.values()),)
        for scores in (p.radar, p.reports):
            assert np.all((scores >= 0) & (scores <= 1))
        for scan in p.tracks:
            for state in scan.values():
                assert state.shape == (6,) and np.isfinite(state).all()
    assert all(p.classes is None for p in results[:2])
    assert all(p.classes.shape == (len(scans),) for p in results[2:])
