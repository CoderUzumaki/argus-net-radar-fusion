"""Coordinate, range-rate, attenuation, and seeded civil motion checks."""

from math import dist, hypot, pi

import numpy as np
import pytest
import yaml

from src.baselines.unprotected_ekf import track_scans
from src.simulator.airspace import DEFAULT_SCENARIO, generate_trajectories
from src.simulator.episode_runner import Detection, RadarScan, position_rmse, run_episode
from src.simulator.radar_network import (
    Point3D,
    cartesian_to_spherical,
    range_rate,
    relative_snr,
    spherical_to_cartesian,
)


@pytest.mark.parametrize(
    "point",
    [(0.0, 0.0, 0.0), (-18.0, 11.0, -20.0), (3021.0, -456.0, 189.0),
     (12.0, -8.0, 500.0), (12.0, -8.0, 1.0), (12.0, -8.0, 42.0)],
)
def test_noiseless_inverse(point: Point3D) -> None:
    origin = (12.0, -8.0, 42.0)
    spherical = cartesian_to_spherical(point, origin)
    assert dist(spherical_to_cartesian(spherical, origin), point) < 1e-3


@pytest.mark.parametrize(
    ("point", "expected"),
    [((1.0, 2.0, 3.0), (0.0, 0.0, 0.0)),
     ((1.0, 5.0, 3.0), (3.0, pi / 2, 0.0)),
     ((1.0, 2.0, 1.0), (2.0, 0.0, -pi / 2))],
)
def test_axis_conventions(point: Point3D, expected: Point3D) -> None:
    assert cartesian_to_spherical(point, (1.0, 2.0, 3.0)) == pytest.approx(expected)


@pytest.mark.parametrize("velocity", [(9, -3, 1), (-9, 3, -1), (0, 0, 0)])
def test_range_rate_matches_range_derivative(velocity: Point3D) -> None:
    displacement = (130.0, -80.0, 25.0)
    h = 1e-3
    forward = hypot(*(x + h * v for x, v in zip(displacement, velocity)))
    backward = hypot(*(x - h * v for x, v in zip(displacement, velocity)))
    derivative = (forward - backward) / (2 * h)
    assert range_rate(displacement, velocity) == pytest.approx(derivative, abs=1e-7)


def test_inverse_fourth_power_snr() -> None:
    reference = relative_snr(5.0, 1000.0)
    assert reference > 0
    assert relative_snr(5.0, 2000.0) / reference == pytest.approx(1 / 16)
    assert relative_snr(20.0, 1000.0) / reference == pytest.approx(4)


@pytest.mark.parametrize("seed", [0, 1, 11])
def test_seeded_civil_trajectories(seed: int) -> None:
    paths = generate_trajectories(seed)
    repeated = generate_trajectories(seed)
    assert 3 <= len(paths) <= 5
    assert {p.profile: p.rcs_m2 for p in paths} == {
        "large_airliner": 20.0, "regional_jet": 5.0, "small_uav": 0.1
    }
    for path, replay in zip(paths, repeated, strict=True):
        assert path.profile == replay.profile
        assert path.states.shape == (60, 6)
        np.testing.assert_array_equal(path.states, replay.states)
        positions = path.states[:, ::2]
        assert (positions >= 0).all() and (positions <= [100000, 100000, 15000]).all()
        velocity = path.states[:, 1::2]
        speed = np.linalg.norm(velocity, axis=1)
        np.testing.assert_allclose(speed, speed[0])
        if path.profile == "large_airliner":
            np.testing.assert_allclose(np.diff(positions, axis=0), velocity[:-1])
        else:
            headings = np.unwrap(np.arctan2(velocity[:, 1], velocity[:, 0]))
            turns = np.diff(headings)
            expected = 1.0 if path.profile == "regional_jet" else 3.0
            np.testing.assert_allclose(np.abs(np.rad2deg(turns)), expected)


def test_clean_episode_structure_and_replay():
    episode = run_episode()
    replay = run_episode()
    np.testing.assert_array_equal(episode.times_s, np.arange(60))
    assert len(episode.scans) == len(episode.times_s)
    assert 3 <= len(episode.truth) <= 5
    assert all(path.states.shape == (60, 6) for path in episode.truth)
    config = yaml.safe_load(DEFAULT_SCENARIO.read_text(encoding="utf-8"))["radar"]
    counts = []
    for i, scan in enumerate(episode.scans):
        assert scan.keys() == config["stations"].keys()
        for station, radar in scan.items():
            spec = config["stations"][station]
            np.testing.assert_allclose(radar.position_m, np.array(spec["position_m"]) +
                                       episode.times_s[i] * np.array(spec["velocity_m_s"]))
            assert isinstance(radar.detections, list)
            counts.append(len(radar.detections))
            for report, again in zip(radar.detections, replay.scans[i][station].detections, strict=True):
                assert report.measurement.shape == (4,)
                assert np.isfinite(report.measurement).all() and report.measurement[0] > 0
                assert -pi <= report.measurement[1] <= pi
                assert report.snr >= config["min_snr"]
                expected_var = np.square(config["noise_floor_std"]) + np.square(config["unit_snr_std"]) / report.snr
                np.testing.assert_allclose(report.variance, expected_var)
                np.testing.assert_array_equal(report.measurement, again.measurement)
    assert max(counts) > len(episode.truth)  # Clutter is present even in a clean episode.


def test_episode_measurements_follow_station_geometry(tmp_path):
    config = yaml.safe_load(DEFAULT_SCENARIO.read_text(encoding="utf-8"))
    config["radar"].update(clutter_mean_per_scan=0, noise_floor_std=[0.] * 4,
                           unit_snr_std=[0.] * 4, min_snr=0.)
    path = tmp_path / "noiseless.yaml"
    path.write_text(yaml.safe_dump(config))
    episode = run_episode(config_path=path)
    limits = np.deg2rad(config["radar"]["elevation_limits_deg"])
    for i, scan in enumerate(episode.scans):
        for station in scan.values():
            expected = []
            for aircraft in episode.truth:
                state = aircraft.states[i]
                polar = cartesian_to_spherical(state[::2], station.position_m)
                if polar[0] <= config["radar"]["max_range_m"] and limits[0] <= polar[2] <= limits[1]:
                    rate = range_rate(state[::2] - station.position_m, state[1::2] - station.velocity_m_s)
                    expected.append([*polar, rate])
            observed = [r.measurement.tolist() for r in station.detections]
            np.testing.assert_allclose(sorted(observed), sorted(expected), atol=1e-12)


@pytest.mark.parametrize("seed", [0, 11])
def test_clean_ekf_tracks_all_aircraft_below_40m(seed):
    episode = run_episode(seed)
    tracks = track_scans(episode.scans, episode.times_s)
    assert len(tracks) == 60
    assert len(tracks[0]) == len(episode.truth)
    assert all(scan.keys() == tracks[0].keys() for scan in tracks)
    assert position_rmse(episode.truth, tracks) < 40.0


def test_position_rmse_uses_3d_distance_and_persistent_ids():
    truth = generate_trajectories(seed=0)
    estimates = [{k: path.states[i].copy() for k, path in reversed(list(enumerate(truth)))}
                 for i in range(60)]
    for scan in estimates:
        for x in scan.values():
            x[::2] += [3, 4, 12]
    assert position_rmse(truth, estimates) == pytest.approx(13.0)
    estimates[-1][0], estimates[-1][1] = estimates[-1][1], estimates[-1][0]
    assert position_rmse(truth, estimates) > 13.0
    estimates[-1].pop(0)
    with pytest.raises(ValueError, match="persistent track"):
        position_rmse(truth, estimates)


def test_ekf_wraps_azimuth_and_gates_inconsistent_doppler():
    def observation(angle, speed):
        return Detection(np.array([10000., angle, 0., speed]),
                         np.array([1., 1e-6, 1e-6, 1.]), 1.)

    def scan(*reports):
        return {"station": RadarScan(np.zeros(3), np.zeros(3), list(reports))}

    first = scan(observation(pi - 0.0001, 0.))
    outlier = observation(-pi + 0.0001, 200.)
    nearby = observation(-pi + 0.0001, 0.)
    times = np.array([0., 1.])
    assert track_scans([first, scan(outlier)], times) == [{}, {}]
    history = track_scans([first, scan(outlier, nearby)], times)
    assert len(history[1]) == 1
    x = next(iter(history[1].values()))
    np.testing.assert_allclose(x[::2], [-10000., 0., 0.], atol=2.)
