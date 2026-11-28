"""Generate a balanced Monte Carlo civil-radar dataset and score the unprotected EKF."""

import argparse
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.attacks import EpisodeClass, LabeledEpisode, apply_attack
from src.attacks.base_attack import DEFAULT_ATTACKS, active_indices
from src.baselines.unprotected_ekf import track_scans
from src.evaluation.metrics import TrackingErrors, tracking_errors
from src.simulator.airspace import DEFAULT_SCENARIO
from src.simulator.episode_runner import run_episode_with_sources


def _save_episode(path: Path, labeled: LabeledEpisode, seed: int, split: str,
                  active_scans: list[int]) -> None:
    """Flatten reports by scan and station, with labels saved as separate arrays."""
    episode = labeled.episode
    names = tuple(episode.scans[0])
    offsets = np.empty((len(episode.scans), len(names) + 1), dtype=np.int64)
    reports = []
    detection_trust = []
    for i, scan in enumerate(episode.scans):
        offsets[i, 0] = len(reports)
        for j, name in enumerate(names):
            reports.extend(scan[name].detections)
            detection_trust.append(labeled.per_detection_trust_gt[i][name])
            offsets[i, j + 1] = len(reports)

    arrays = {
        "times_s": episode.times_s,
        "radar_names": np.asarray(names),
        "radar_positions_m": np.asarray([[scan[name].position_m for name in names]
                                         for scan in episode.scans]),
        "radar_velocities_m_s": np.asarray([[scan[name].velocity_m_s for name in names]
                                            for scan in episode.scans]),
        "detection_offsets": offsets,
        "measurements": np.asarray([report.measurement for report in reports]).reshape(-1, 4),
        "measurement_variances": np.asarray([report.variance for report in reports]).reshape(-1, 4),
        "snr": np.asarray([report.snr for report in reports]),
        "truth_states": np.stack([aircraft.states for aircraft in episode.truth], axis=1),
        "episode_class": np.int64(labeled.episode_class),
        "per_radar_trust_gt": labeled.per_radar_trust_gt,
        "per_detection_trust_gt": np.concatenate(detection_trust),
        "evaluation_scan_bounds": np.asarray(active_scans),
        "seed": np.uint64(seed),
        "split": np.asarray(split),
    }
    stream = NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp",
                                delete=False)
    temp_path = Path(stream.name)
    try:
        with stream:
            np.savez_compressed(stream, **arrays)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def _generate(job, *, out_dir: Path, settings: dict, radar: dict):
    index, episode_class, seed, split = job
    clean, sources = run_episode_with_sources(seed)
    labeled = apply_attack(clean, sources, episode_class, seed, settings, radar)
    window = active_indices(settings, len(clean.scans))
    baseline = tracking_errors(clean.truth, track_scans(clean.scans, clean.times_s),
                               window, **settings["evaluation"])
    observed = baseline
    if episode_class != EpisodeClass.Normal:
        tracks = track_scans(labeled.episode.scans, clean.times_s)
        observed = tracking_errors(clean.truth, tracks, window, **settings["evaluation"])
    _save_episode(out_dir / f"episode_{index:05d}.npz", labeled, seed, split,
                  settings["active_scans"])
    return episode_class, baseline, observed


def _jobs(count: int, seed: int, settings: dict):
    sequence = np.random.SeedSequence(seed)
    order, episodes = sequence.spawn(2)
    rng = np.random.default_rng(order)
    per_class = count // len(EpisodeClass)
    validation = test = 0
    if per_class >= 3:
        validation = max(1, round(per_class * settings["validation_fraction"]))
        test = max(1, round(per_class * settings["test_fraction"]))
    train = per_class - validation - test
    if train < 1:
        raise ValueError("The dataset split must leave at least one training episode per class")
    split_names = ["train"] * train + ["val"] * validation + ["test"] * test
    assignments = [(episode_class, split) for episode_class in EpisodeClass for split in split_names]
    rng.shuffle(assignments)
    seeds = [int(child.generate_state(1, dtype=np.uint64)[0]) for child in episodes.spawn(count)]
    return [(i, episode_class, episode_seed, split)
            for i, ((episode_class, split), episode_seed) in enumerate(zip(assignments, seeds, strict=True))]


def _print_errors(name: str, clean: TrackingErrors, observed: TrackingErrors) -> None:
    print(f"{name} | mean OSPA {clean.mean_ospa_m:.2f} -> {observed.mean_ospa_m:.2f} m | "
          f"3D position RMSE (all tracks) {clean.all_track_position_rmse_m:.2f} -> "
          f"{observed.all_track_position_rmse_m:.2f} m | matched RMSE "
          f"{clean.position_rmse_m:.2f} -> {observed.position_rmse_m:.2f} m")


def main() -> None:
    settings = yaml.safe_load(DEFAULT_ATTACKS.read_text(encoding="utf-8"))
    scenario = yaml.safe_load(DEFAULT_SCENARIO.read_text(encoding="utf-8"))
    dataset = settings["dataset"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-episodes", type=int, default=dataset["n_episodes"],
                        help="Total episodes, a positive multiple of four")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw_episodes"))
    parser.add_argument("--seed", type=int, default=scenario["episode_seed"])
    args = parser.parse_args()
    if args.n_episodes <= 0 or args.n_episodes % len(EpisodeClass):
        parser.error("--n-episodes must be a positive multiple of four for exact class balance")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = _jobs(args.n_episodes, args.seed, dataset)
    workers = min(os.cpu_count() or 1, dataset["max_workers"], len(jobs))
    generate = partial(_generate, out_dir=args.out_dir, settings=settings, radar=scenario["radar"])
    clean = {episode_class: TrackingErrors() for episode_class in EpisodeClass}
    observed = clean.copy()
    counts = Counter()
    print(f"Generating {len(jobs)} episodes with {workers} workers in {args.out_dir}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for episode_class, baseline, result in executor.map(generate, jobs):
            counts[episode_class] += 1
            clean[episode_class] += baseline
            observed[episode_class] += result

    balance = ", ".join(f"{label.name}={counts[label]}" for label in EpisodeClass)
    first, last = settings["active_scans"]
    print(f"Class balance | {balance}")
    print(f"Unprotected EKF, scans {first}-{last} (paired clean -> observed)")
    for label in EpisodeClass:
        _print_errors(label.name, clean[label], observed[label])
    _print_errors("All anomaly episodes",
                  sum((clean[label] for label in EpisodeClass if label != EpisodeClass.Normal), TrackingErrors()),
                  sum((observed[label] for label in EpisodeClass if label != EpisodeClass.Normal), TrackingErrors()))


if __name__ == "__main__":
    main()
