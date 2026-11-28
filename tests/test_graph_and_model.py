from collections import Counter
from pathlib import Path
import runpy

import numpy as np
import pytest
import torch

from src.baselines.unprotected_ekf import track_scans
from src.graph.dataset import EpisodeInfo, GraphWindowDataset, WindowLabels, collate_windows, pack_windows, split_episodes
from src.graph.graph_builder import ASSOCIATES, EDGE_DIMS, OBSERVES, TEMPORAL, GraphBuilder, load_train_config
from src.models.explainer import extract_attention
from src.models.losses import STGATLoss
from src.models.st_gat import STGAT
from src.simulator.episode_runner import Detection, RadarScan
from src.simulator.radar_network import cartesian_to_spherical


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous_threads)


@pytest.fixture
def observations():
    scans = []
    for step in range(5):
        target = np.array([10000.0 + 100.0 * step, 0.0, 0.0])
        scan = {}
        for name, origin in (("a", np.zeros(3)), ("b", np.array([0.0, 1000.0, 0.0]))):
            polar = cartesian_to_spherical(target, origin)
            scan[name] = RadarScan(origin, np.zeros(3), [Detection(np.array([*polar, 96.0]),
                                                                 np.array([100.0, 1e-6, 1e-6, 4.0]), 20.0)])
        scans.append(scan)
    return scans, np.arange(len(scans), dtype=float)


def _write_archive(path, observations, label):
    scans, times = observations
    # One report from each station.
    offsets = np.column_stack([np.arange(len(scans)) * 2 + i for i in range(3)])
    reports = [report for scan in scans for radar in scan.values() for report in radar.detections]
    np.savez(path, times_s=times, radar_names=list(scans[0]),
             radar_positions_m=[[radar.position_m for radar in scan.values()] for scan in scans],
             radar_velocities_m_s=[[radar.velocity_m_s for radar in scan.values()] for scan in scans],
             detection_offsets=offsets, measurements=[r.measurement for r in reports],
             measurement_variances=[r.variance for r in reports], snr=[r.snr for r in reports],
             episode_class=label, evaluation_scan_bounds=[1 + label, len(scans)],
             per_radar_trust_gt=np.full((len(scans), 2), 1 - label),
             per_detection_trust_gt=np.full(len(reports), 1 - label),
             truth_states=np.full((len(scans), 1, 6), label), attacker_radar_ids=[label],
             true_target_ids=[label], seed=label, split=("train", "val")[label])


def test_changing_supervision_cannot_change_graphs(tmp_path, observations):
    infos = []
    for label in (0, 1):
        path = tmp_path / f"episode_{label}.npz"
        _write_archive(path, observations, label)
        infos.append(EpisodeInfo(path, label, len(observations[0])))
    dataset = GraphWindowDataset(infos)
    (left, left_labels), (right, right_labels) = dataset[0], dataset[1]
    assert len(left) == len(right) == 5
    assert left_labels.episode_class.item() == 0
    assert right_labels.episode_class.item() == 1
    assert left_labels.radar_trust.tolist() == left_labels.detection_trust.tolist() == [1, 1]
    assert right_labels.radar_trust.tolist() == right_labels.detection_trust.tolist() == [0, 0]
    for a, b in zip(left, right, strict=True):
        assert not a.to_dict().get("_global_store") and not b.to_dict().get("_global_store")
        assert set(a.node_types) == {"radar", "detection"}
        assert set(a.edge_types) == set(EDGE_DIMS)
        assert set(a["radar"].keys()) == {"x"}
        assert set(a["detection"].keys()) == {"x", "is_current"}
        for relation in EDGE_DIMS:
            expected = {"edge_index", "edge_attr", "previous_rows"} if relation == TEMPORAL else {"edge_index", "edge_attr"}
            assert set(a[relation].keys()) == expected
        for key in [*a.node_types, *a.edge_types]:
            for feature, value in a[key].items():
                torch.testing.assert_close(value, b[key][feature], rtol=0, atol=0)


def test_observable_features_and_temporal_direction(observations):
    scans, times = observations
    first, second, *_ = GraphBuilder().build_episode(scans, times)
    diagnostics = []
    track_scans(scans, times, innovations=diagnostics)
    torch.testing.assert_close(second["radar"].x[:, 4],
                               torch.tensor([item.mean_distance for item in diagnostics[0].values()]))
    assert second["radar"].x.shape == (2, 6)
    assert second["detection"].x.shape == (4, 10)
    assert second["detection"].is_current.tolist() == [True, True, False, False]
    torch.testing.assert_close(second["detection"].x[0, :8],
                               torch.tensor([10100.0, 0, 0, 96, 1, 0, 0, 20]))
    assert second["detection"].x[0, 8].item() == pytest.approx(20 * 10100.0 ** 4 / 4e21)
    assert second["detection"].x[0, 9].item() == pytest.approx(4.0)
    assert second[OBSERVES].edge_index.tolist() == [[0, 1], [0, 1]]
    assert second[ASSOCIATES].edge_index.tolist() == [[0, 1], [1, 0]]
    assert second[TEMPORAL].edge_index.tolist() == [[2, 3], [0, 1]]
    assert second[TEMPORAL].previous_rows.tolist() == [0, 1]
    assert second.validate()
    assert first[TEMPORAL].edge_attr.shape == (0, 2)


@pytest.mark.parametrize("all_empty", [False, True])
def test_empty_detections_support_backward(observations, all_empty):
    scans, times = observations
    empty = [{name: RadarScan(radar.position_m, radar.velocity_m_s, [])
              for name, radar in scan.items()} for scan in scans]
    graphs = GraphBuilder().build_episode(empty if all_empty else [*scans[:-1], empty[-1]], times)
    last = graphs[-1]
    assert last["detection"].x.shape == (0, 10)
    for relation, dim in EDGE_DIMS.items():
        assert last[relation].edge_index.shape == (2, 0)
        assert last[relation].edge_attr.shape == (0, dim)
    model = STGAT()
    batch = pack_windows([graphs])
    output = model(batch)
    labels = WindowLabels(torch.tensor([0]), torch.tensor([True]), torch.ones(2), torch.empty(0))
    loss = STGATLoss()(output, labels, batch.detection_pairs)
    loss.backward()
    assert output.attack_logits.shape == (1, 4)
    assert output.radar_trust.shape == (2,)
    assert output.detection_trust.shape == (0,)
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_batched_outputs_finite_gradients_and_attention(observations):
    graphs = GraphBuilder().build_episode(*observations)
    labels = WindowLabels(torch.tensor(1), torch.tensor(True), torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]))
    batch, targets = collate_windows([(graphs, labels), (graphs, labels)])
    assert batch.graphs.num_graphs == len(graphs)
    assert batch.detection_pairs.tolist() == [[0, 1, 2, 3], [0, 1, 2, 3]]
    model = STGAT()
    output = model(batch)
    assert output.attack_logits.shape == (2, 4)
    assert output.radar_trust.shape == output.detection_trust.shape == (4,)
    assert torch.all((0 <= output.detection_trust) & (output.detection_trust <= 1))
    assert torch.all((0 <= output.radar_trust) & (output.radar_trust <= 1))
    loss = STGATLoss()(output, targets, batch.detection_pairs)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model(graphs).attack_logits.shape == (1, 4)

    layers = extract_attention(model, graphs[-1])
    assert model.training
    assert len(layers) == 2
    for layer in layers:
        assert set(layer) == set(EDGE_DIMS)
        for relation, attention in layer.items():
            torch.testing.assert_close(attention.edge_index, graphs[-1][relation].edge_index)
            assert attention.coefficients.shape == (attention.edge_index.size(1), 4)
            for target in attention.edge_index[1].unique():
                torch.testing.assert_close(attention.coefficients[attention.edge_index[1] == target].sum(dim=0),
                                           torch.ones(4))
    assert extract_attention(model, graphs[0])[0][TEMPORAL].coefficients.shape == (0, 4)


def test_episode_splits_are_disjoint_and_stratified(tmp_path):
    for index in range(48):
        np.savez(tmp_path / f"episode_{index:04d}.npz", episode_class=index % 4, times_s=np.arange(60))
    settings = load_train_config()["dataset"]
    full = split_episodes(tmp_path, settings)
    smoke = split_episodes(tmp_path, settings, max_episodes=40)
    assert smoke == split_episodes(tmp_path, settings, max_episodes=40)
    assert tuple(map(len, full.values())) == (32, 8, 8)
    assert tuple(map(len, smoke.values())) == (26, 7, 7)
    assert len({e.path for split in smoke.values() for e in split}) == 40
    assert Counter(e.episode_class for split in smoke.values() for e in split) == dict.fromkeys(range(4), 10)
    for name, split in smoke.items():
        assert set(split) <= set(full[name])
        counts = Counter(e.episode_class for e in split)
        assert len(counts) == 4
        assert max(counts.values()) - min(counts.values()) <= 1


def test_training_checkpoint_reloads_with_weights_only(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "02_train_models.py"
    save_checkpoint = runpy.run_path(str(script))["_save_checkpoint"]
    config = load_train_config()
    model = STGAT(config["model"])
    optimizer = torch.optim.AdamW(model.parameters())
    path = tmp_path / "stgat_best.pt"
    save_checkpoint(path, model, optimizer, config, 2, 2.5, np.float64(0.25), np.float32(0.75))
    saved = torch.load(path, map_location="cpu", weights_only=True)
    STGAT(saved["config"]["model"]).load_state_dict(saved["model_state_dict"], strict=True)
    assert saved["epoch"] == 2
    assert type(saved["val_macro_f1"]) is float and saved["val_macro_f1"] == 0.25
    assert type(saved["val_trust_auroc"]) is float and saved["val_trust_auroc"] == 0.75
