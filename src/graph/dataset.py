"""Episode-stratified sliding windows over the Phase 2 NPZ archive."""

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import accumulate
from multiprocessing import get_context
import os
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset
from torch_geometric.data import Batch, HeteroData

from src.graph.graph_builder import GraphBuilder, OBSERVES, TEMPORAL, load_train_config
from src.simulator.episode_runner import Detection, RadarScan


@dataclass(frozen=True)
class EpisodeInfo:
    path: Path
    episode_class: int
    scan_count: int


def _split_sizes(count: int, weights: dict) -> list[int]:
    quotas = count * np.array(list(weights.values())) / sum(weights.values())
    sizes = quotas.astype(int)
    # Break equal remainders in favor of held-out data.
    order = sorted(range(len(weights)), key=lambda i: (round(quotas[i] - sizes[i], 10), i), reverse=True)
    for index in order[:count - sizes.sum()]:
        sizes[index] += 1
    return sizes.tolist()


def _stratified_order(by_class: dict, labels: list[int]) -> list[EpisodeInfo]:
    # The rank spaces each class throughout the result in proportion to its size.
    ranked = [(float((rank + 0.5) / len(by_class[label])), episode)
              for label in labels for rank, episode in enumerate(by_class[label])]
    ranked.sort(key=lambda item: item[0])
    return [episode for _, episode in ranked]


def split_episodes(data_dir: Path, settings: dict, max_episodes: int | None = None) -> dict[str, list[EpisodeInfo]]:
    """Repartition by episode class using the Phase 3 ratios and seed."""
    by_class = defaultdict(list)
    for path in sorted(data_dir.glob("*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            label = int(archive["episode_class"])
            by_class[label].append(EpisodeInfo(path, label, len(archive["times_s"])))
    total = sum(map(len, by_class.values()))
    if not total:
        raise ValueError(f"No episode archives found in {data_dir}")
    if max_episodes is not None and max_episodes < 1:
        raise ValueError("max_episodes must be positive")
    count = total if max_episodes is None else min(max_episodes, total)
    rng = np.random.default_rng(settings["seed"])
    weights = settings["split_weights"]
    labels = sorted(by_class)
    for label in labels:
        rng.shuffle(by_class[label])
    ordered = _stratified_order(by_class, labels)
    splits = {}
    full_start = subset_start = 0
    for name, size, limit in zip(weights, _split_sizes(total, weights), _split_sizes(count, weights), strict=True):
        episodes = ordered[full_start:full_start + size]
        if limit < size:
            # Keep split membership fixed across run sizes. Rotate class tie-breaking
            # so rounding does not repeatedly favor the same class in smoke subsets.
            partition = defaultdict(list)
            for episode in episodes:
                partition[episode.episode_class].append(episode)
            shift = subset_start % len(labels)
            episodes = _stratified_order(partition, labels[shift:] + labels[:shift])[:limit]
        splits[name] = episodes
        full_start += size
        subset_start += limit
    return splits


@dataclass
class WindowLabels:
    episode_class: Tensor
    in_evaluation_window: Tensor
    radar_trust: Tensor
    detection_trust: Tensor

    def to(self, device) -> "WindowLabels":
        return WindowLabels(self.episode_class.to(device), self.in_evaluation_window.to(device),
                            self.radar_trust.to(device), self.detection_trust.to(device))


@dataclass
class _EpisodeData:
    graphs: list[HeteroData]
    offsets: np.ndarray
    radar_trust: Tensor
    detection_trust: Tensor
    evaluation_bounds: tuple[int, int]


def read_observations(archive):
    """Decode only the archived observables, preserving the label-sidecar row order."""
    times, names = archive["times_s"], archive["radar_names"]
    positions, velocities = archive["radar_positions_m"], archive["radar_velocities_m_s"]
    offsets, measurements = archive["detection_offsets"], archive["measurements"]
    variances, snr = archive["measurement_variances"], archive["snr"]
    reports = [Detection(z, v, s) for z, v, s in zip(measurements, variances, snr, strict=True)]
    scans = [{name: RadarScan(positions[i, j], velocities[i, j], reports[row[j]:row[j + 1]])
              for j, name in enumerate(names)} for i, row in enumerate(offsets)]
    return scans, times, offsets


def _read_episode(path: Path, builder: GraphBuilder, *, for_process: bool = False):
    with np.load(path, allow_pickle=False) as archive:
        scans, times, offsets = read_observations(archive)
        graphs = builder.build_episode(scans, times)
        if for_process:
            # Transfer arrays through the pool without retaining shared-memory handles
            # for every tensor in the full corpus.
            for graph in graphs:
                graph.apply(Tensor.numpy)
        return (graphs, offsets, archive["per_radar_trust_gt"].astype(np.float32),
                archive["per_detection_trust_gt"].astype(np.float32),
                tuple(map(int, archive["evaluation_scan_bounds"])))


def _cache_episode(graphs, offsets, radar_trust, detection_trust, evaluation_bounds, *, from_process=False):
    if from_process:
        for graph in graphs:
            graph.apply(torch.from_numpy)
    return _EpisodeData(graphs, offsets, torch.from_numpy(radar_trust), torch.from_numpy(detection_trust),
                        evaluation_bounds)


class GraphWindowDataset(Dataset):
    """Keep each episode's scan graphs in RAM for all overlapping windows and epochs."""

    def __init__(self, episodes: list[EpisodeInfo], *, config: dict | None = None,
                 builder: GraphBuilder | None = None):
        config = load_train_config() if config is None else config
        self.window_size = config["model"]["temporal_window"]
        self.episodes = episodes
        self.window_bounds = [0, *accumulate(max(0, e.scan_count - self.window_size + 1) for e in episodes)]
        paths = list(dict.fromkeys(info.path for info in episodes))
        workers = min(config["dataset"].get("preprocess_workers", 1), os.cpu_count() or 1, len(paths))
        graph_builder = GraphBuilder(config["graph"]) if builder is None else builder
        if workers > 1 and builder is None:
            load = partial(_read_episode, builder=graph_builder, for_process=True)
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                     initializer=torch.set_num_threads, initargs=(1,)) as pool:
                self._cache = {path: _cache_episode(*payload, from_process=True)
                               for path, payload in zip(paths, pool.map(load, paths), strict=True)}
        else:
            # Caller-supplied builders can carry state or be unpickleable.
            self._cache = {path: _cache_episode(*_read_episode(path, graph_builder)) for path in paths}

    def __len__(self) -> int:
        return self.window_bounds[-1]

    def __getitem__(self, index: int) -> tuple[list[HeteroData], WindowLabels]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode_index = bisect_right(self.window_bounds, index) - 1
        start = index - self.window_bounds[episode_index]
        end = start + self.window_size - 1
        info = self.episodes[episode_index]
        episode = self._cache[info.path]
        lo, hi = episode.evaluation_bounds
        labels = WindowLabels(
            torch.tensor(info.episode_class), torch.tensor(lo <= end + 1 <= hi), episode.radar_trust[end],
            episode.detection_trust[episode.offsets[end, 0]:episode.offsets[end, -1]],
        )
        return episode.graphs[start:end + 1], labels


@dataclass
class ScanReadout:
    radar_rows: Tensor
    radar_window: Tensor
    detection_rows: Tensor
    detection_window: Tensor
    detection_radar: Tensor

    def to(self, device) -> "ScanReadout":
        return ScanReadout(self.radar_rows.to(device), self.radar_window.to(device),
                           self.detection_rows.to(device), self.detection_window.to(device),
                           self.detection_radar.to(device))


@dataclass
class WindowBatch:
    graphs: Batch
    window_rows: Tensor
    previous: ScanReadout
    current: ScanReadout
    detection_pairs: Tensor

    def to(self, device) -> "WindowBatch":
        return WindowBatch(self.graphs.to(device), self.window_rows.to(device), self.previous.to(device),
                           self.current.to(device), self.detection_pairs.to(device))


def pack_windows(windows: Sequence[Sequence[HeteroData]]) -> WindowBatch:
    """Batch each distinct scan once, even when adjacent windows share it."""
    if not windows or len(windows[0]) < 2 or any(len(window) != len(windows[0]) for window in windows):
        raise ValueError("Pack equally sized windows of at least two scans")
    unique = {}
    rows = []
    for window in windows:
        row = []
        for graph in window:
            index, _ = unique.setdefault(id(graph), (len(unique), graph))
            row.append(index)
        rows.append(row)
    graphs = [graph for _, graph in unique.values()]
    packed = Batch.from_data_list(graphs)
    device = packed["radar"].x.device
    window_rows = torch.tensor(rows, device=device)

    def readout(step: int) -> ScanReadout:
        radars, detections, detection_radar = [], [], []
        radar_count, detection_count = [], []
        radar_offset = 0
        for window, row in zip(windows, rows, strict=True):
            graph, scan = window[step], row[step]
            count = graph["radar"].num_nodes
            edges = graph[OBSERVES].edge_index
            radars.append(torch.arange(count, device=device) + packed["radar"].ptr[scan])
            detections.append(edges[1] + packed["detection"].ptr[scan])
            detection_radar.append(edges[0] + radar_offset)
            radar_count.append(count)
            detection_count.append(edges.size(1))
            radar_offset += count
        indices = torch.arange(len(windows), device=device)
        return ScanReadout(torch.cat(radars), indices.repeat_interleave(torch.tensor(radar_count, device=device)),
                           torch.cat(detections), indices.repeat_interleave(torch.tensor(detection_count, device=device)),
                           torch.cat(detection_radar))

    pairs = []
    previous_offset = current_offset = 0
    for window in windows:
        graph = window[-1]
        temporal = graph[TEMPORAL]
        pairs.append(torch.stack((temporal.previous_rows + previous_offset, temporal.edge_index[1] + current_offset)))
        previous_offset += window[-2][OBSERVES].edge_index.size(1)
        current_offset += graph[OBSERVES].edge_index.size(1)
    return WindowBatch(packed, window_rows, readout(-2), readout(-1), torch.cat(pairs, dim=1))


def collate_windows(examples) -> tuple[WindowBatch, WindowLabels]:
    windows, labels = zip(*examples)
    return pack_windows(windows), WindowLabels(
        torch.stack([label.episode_class for label in labels]),
        torch.stack([label.in_evaluation_window for label in labels]),
        torch.cat([label.radar_trust for label in labels]),
        torch.cat([label.detection_trust for label in labels]),
    )
