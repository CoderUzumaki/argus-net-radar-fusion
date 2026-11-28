"""Timing, physical signatures, supervision alignment and EKF robustness."""

from collections import Counter
from dataclasses import fields
from itertools import combinations
from pathlib import Path
import runpy

import numpy as np
import pytest
import yaml

from src.attacks import EpisodeClass, apply_attack
from src.attacks.base_attack import DEFAULT_ATTACKS, active_indices
from src.baselines.unprotected_ekf import track_scans
from src.evaluation.metrics import tracking_errors
from src.simulator.airspace import DEFAULT_SCENARIO, Trajectory
from src.simulator.episode_runner import Detection, run_episode_with_sources
from src.simulator.radar_network import cartesian_to_spherical, range_rate, spherical_to_cartesian


@pytest.fixture(scope="module")
def scenario():
    settings = yaml.safe_load(DEFAULT_ATTACKS.read_text(encoding="utf-8"))
    radar = yaml.safe_load(DEFAULT_SCENARIO.read_text(encoding="utf-8"))["radar"]
    clean, sources = run_episode_with_sources(seed=0)
    return clean, sources, settings, radar


@pytest.fixture(scope="module")
def labeled_episodes(scenario):
    clean, sources, settings, radar = scenario
    return {label: apply_attack(clean, sources, label, 0, settings, radar) for label in EpisodeClass}


def _compromised(labeled, i):
    return [name for name, trust in zip(labeled.episode.scans[i], labeled.per_radar_trust_gt[i], strict=True)
            if trust == 0]


@pytest.mark.parametrize("label", EpisodeClass)
def test_timing_and_detection_schema(label, scenario, labeled_episodes):
    clean, sources, _, _ = scenario
    labeled = labeled_episodes[label]
    assert labeled.episode_class == label
    assert [int(member) for member in EpisodeClass] == [0, 1, 2, 3]
    assert {field.name for field in fields(Detection)} == {"measurement", "variance", "snr"}
    active = () if label == EpisodeClass.Normal else tuple(range(16, 46))
    changed = np.any(labeled.per_radar_trust_gt < 1, axis=1)
    assert tuple(np.flatnonzero(changed) + 1) == active
    assert set(np.unique(labeled.per_radar_trust_gt)) <= {0, 1}

    for i, scan in enumerate(labeled.episode.scans):
        for name, station in scan.items():
            trust = labeled.per_detection_trust_gt[i][name]
            original = clean.scans[i][name]
            assert len(trust) == len(station.detections)
            assert set(np.unique(trust)) <= {0, 1}
            if name not in _compromised(labeled, i):
                assert station is original
                np.testing.assert_array_equal(trust, 1)
            trusted = [report for report, value in zip(station.detections, trust, strict=True) if value == 1]
            if label == EpisodeClass.GhostInjection:
                assert len(trusted) == len(original.detections)
                assert all(a is b for a, b in zip(trusted, original.detections, strict=True))
            else:
                for k, value in enumerate(trust):
                    if value == 0:
                        assert sources[i][name][k] is not None
                    else:
                        assert station.detections[k] is original.detections[k]
            for report in station.detections:
                assert report.measurement.shape == report.variance.shape == (4,)
                assert report.measurement.dtype.kind == report.variance.dtype.kind == "f"
                assert np.isfinite(report.measurement).all() and report.measurement[0] > 0


def test_ghost_stations_see_one_shared_3d_path(scenario):
    clean, sources, settings, radar = scenario
    noiseless = dict(radar, noise_floor_std=[0.0] * 4, unit_snr_std=[0.0] * 4)
    labeled = apply_attack(clean, sources, EpisodeClass.GhostInjection, 0, settings, noiseless)
    window = active_indices(settings, len(clean.scans))
    chosen = _compromised(labeled, window.start)
    assert len(chosen) in (2, 3)
    config = settings["ghost_injection"]
    velocity = np.asarray(config["velocity_m_s"])
    path = []
    for i in window:
        scan = labeled.episode.scans[i]
        assert _compromised(labeled, i) == chosen
        for left, right in combinations(chosen, 2):
            assert np.linalg.norm(scan[left].position_m - scan[right].position_m) <= config["max_station_separation_m"]
        positions = []
        for name, station in scan.items():
            injected = np.flatnonzero(labeled.per_detection_trust_gt[i][name] == 0)
            if name not in chosen:
                assert len(injected) == 0
                assert station is clean.scans[i][name]
                continue
            assert len(injected) == 1
            report = station.detections[injected.item()]
            z = report.measurement
            point = np.asarray(spherical_to_cartesian(z[:3], station.position_m))
            positions.append(point)
            assert z[3] == pytest.approx(range_rate(point - station.position_m, velocity - station.velocity_m_s))
            assert report.snr >= radar["min_snr"]
        for other in positions[1:]:
            np.testing.assert_allclose(other, positions[0], atol=1e-8)
        path.append(positions[0])
        honest = [station for name, station in scan.items() if name not in chosen]
        assert all(cartesian_to_spherical(positions[0], station.position_m)[0] < radar["max_range_m"]
                   for station in honest)
    np.testing.assert_allclose(np.diff(path, axis=0), np.tile(velocity, (len(path) - 1, 1)), atol=1e-8)


def test_synchronized_range_pull_off_decouples_doppler(scenario, labeled_episodes):
    clean, sources, settings, _ = scenario
    labeled = labeled_episodes[EpisodeClass.SyncRGPO]
    window = active_indices(settings, len(clean.scans))
    chosen = _compromised(labeled, window.start)
    assert len(chosen) == 2
    start = clean.times_s[window.start]
    acceleration = settings["sync_rgpo"]["drag_acceleration_m_s2"]
    targets = set()
    previous = {}
    for i in window:
        assert _compromised(labeled, i) == chosen
        for name in chosen:
            offsets = np.flatnonzero(labeled.per_detection_trust_gt[i][name] == 0)
            assert len(offsets) == 1
            k = offsets.item()
            targets.add(sources[i][name][k])
            base_z = clean.scans[i][name].detections[k].measurement
            edited_z = labeled.episode.scans[i][name].detections[k].measurement
            elapsed = clean.times_s[i] - start
            assert edited_z[0] - base_z[0] == pytest.approx(0.5 * acceleration * elapsed**2)
            np.testing.assert_array_equal(edited_z[1:], base_z[1:])
            if name in previous:
                base_prev, edited_prev = previous[name]
                dt = clean.times_s[i] - clean.times_s[i - 1]
                clean_residual = (base_z[0] - base_prev) / dt - base_z[3]
                edited_residual = (edited_z[0] - edited_prev) / dt - edited_z[3]
                assert edited_residual - clean_residual == pytest.approx(acceleration * (elapsed - dt / 2))
                if i == window.stop - 1:
                    assert abs(edited_residual) > 5 * abs(clean_residual)
            previous[name] = (base_z[0], edited_z[0])
    assert len(targets) == 1 and None not in targets


def test_collusion_translates_all_common_returns_with_consistent_doppler(scenario, labeled_episodes):
    clean, sources, settings, _ = scenario
    labeled = labeled_episodes[EpisodeClass.NodeCollusion]
    window = active_indices(settings, len(clean.scans))
    chosen = _compromised(labeled, window.start)
    assert len(chosen) == 2
    bias = np.asarray(settings["node_collusion"]["spatial_bias_m"])
    for i in window:
        assert _compromised(labeled, i) == chosen
        common = (set(sources[i][chosen[0]]) & set(sources[i][chosen[1]])) - {None}
        for name in chosen:
            station = clean.scans[i][name]
            edited = labeled.episode.scans[i][name].detections
            trust = labeled.per_detection_trust_gt[i][name]
            assert {sources[i][name][k] for k in np.flatnonzero(trust == 0)} == common
            for target in common:
                k = sources[i][name].index(target)
                states = clean.truth[target].states
                position, velocity = states[i, ::2], states[i, 1::2]
                origin = station.position_m
                relative_velocity = velocity - station.velocity_m_s
                original = np.array([*cartesian_to_spherical(position, origin),
                                     range_rate(position - origin, relative_velocity)])
                nominal = (edited[k].measurement - station.detections[k].measurement) + original
                np.testing.assert_allclose(spherical_to_cartesian(nominal[:3], origin), position + bias, atol=1e-8)
                before = clean.scans[i - 1][name].position_m
                after = clean.scans[i + 1][name].position_m
                central_difference = (np.linalg.norm(states[i + 1, ::2] + bias - after)
                                      - np.linalg.norm(states[i - 1, ::2] + bias - before))
                central_difference /= clean.times_s[i + 1] - clean.times_s[i - 1]
                assert nominal[3] == pytest.approx(central_difference, abs=0.1)


@pytest.fixture(scope="module")
def clean_errors(scenario):
    clean, _, settings, _ = scenario
    tracks = track_scans(clean.scans, clean.times_s)
    return tracking_errors(clean.truth, tracks, range(15, 45), **settings["evaluation"])


@pytest.mark.parametrize("label", [EpisodeClass.GhostInjection, EpisodeClass.SyncRGPO, EpisodeClass.NodeCollusion])
def test_unprotected_ekf_degrades_in_active_window(label, scenario, labeled_episodes, clean_errors):
    _, _, settings, _ = scenario
    episode = labeled_episodes[label].episode
    tracks = track_scans(episode.scans, episode.times_s)
    degraded = tracking_errors(episode.truth, tracks, range(15, 45), **settings["evaluation"])
    assert degraded.mean_ospa_m > 5 * clean_errors.mean_ospa_m
    assert degraded.all_track_position_rmse_m > 5 * clean_errors.all_track_position_rmse_m


def test_tracking_errors_distinguish_false_tracks_from_aircraft_localization():
    actual = np.zeros(6)
    false_track = np.array([1000., 0., 0., 0., 0., 0.])
    truth = [Trajectory("test", 1., actual[None, :])]
    errors = tracking_errors(truth, [{0: actual, 1: false_track}], range(1), 2, 500.)
    assert errors.mean_ospa_m == pytest.approx(500 / np.sqrt(2))
    assert errors.position_rmse_m == 0
    assert errors.all_track_position_rmse_m == pytest.approx(1000 / np.sqrt(2))

    missed = tracking_errors(truth, [{}], range(1), 2, 500.)
    assert missed.mean_ospa_m == 500
    assert np.isnan(missed.position_rmse_m)


def test_archive_offsets_labels_and_seeded_class_balance(tmp_path, scenario, labeled_episodes):
    script = Path(__file__).resolve().parents[1] / "scripts" / "01_generate_dataset.py"
    generator = runpy.run_path(str(script))
    _, _, settings, _ = scenario
    jobs = generator["_jobs"](20, 0, settings["dataset"])
    assert jobs == generator["_jobs"](20, 0, settings["dataset"])
    assert jobs != generator["_jobs"](20, 1, settings["dataset"])
    assert len({seed for _, _, seed, _ in jobs}) == 20
    assert Counter((label, split) for _, label, _, split in jobs) == {
        (label, split): count for label in EpisodeClass for split, count in [("train", 3), ("val", 1), ("test", 1)]
    }
    labeled = labeled_episodes[EpisodeClass.GhostInjection]
    path = tmp_path / "episode_00000.npz"
    generator["_save_episode"](path, labeled, 0, "train", settings["active_scans"])
    with np.load(path, allow_pickle=False) as archive:
        assert all(archive[key].dtype.kind != "O" for key in archive.files)
        assert "detection_sources" not in archive.files
        assert archive["episode_class"].item() == EpisodeClass.GhostInjection
        np.testing.assert_array_equal(archive["per_radar_trust_gt"], labeled.per_radar_trust_gt)
        data = archive["measurements"]
        labels = archive["per_detection_trust_gt"]
        offsets = archive["detection_offsets"]
        assert len(data) == len(labels) == offsets[-1, -1]
        assert data.shape[1] == 4
        for i, scan in enumerate(labeled.episode.scans):
            for j, (name, station) in enumerate(scan.items()):
                left, right = offsets[i, j:j + 2]
                np.testing.assert_array_equal(data[left:right],
                                              np.asarray([r.measurement for r in station.detections]).reshape(-1, 4))
                np.testing.assert_array_equal(labels[left:right], labeled.per_detection_trust_gt[i][name])
