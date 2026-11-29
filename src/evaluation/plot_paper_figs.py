"""Export the five IEEE-width figures from closed-loop replays and Phase 4 tables."""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
import numpy as np
import torch
from tqdm import tqdm

from src.evaluation.replay import (
    CONSENSUS, FUSION, ROOT, UNPROTECTED, EpisodeClass, compare_filters, load_model,
    ospa_series, read_episode, replay, station_layout, test_partition, track_paths,
)
from src.graph.graph_builder import ASSOCIATES, OBSERVES, load_train_config

RESULTS = ROOT / "results"
NAMES = ("fig1_trajectory_comparison", "fig2_trust_timeline", "fig3_gnn_attention",
         "fig4_ospa_over_time", "fig5_benchmark_and_severity")
COLORS = ("#0072B2", "#D55E00", "#009E73", "#8D5089", "#996800", "#333333")
MARKERS = ("o", "s", "^", "D", "v", "P")
STYLE = {"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
         "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 10,
         "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .65,
         "pdf.fonttype": 42, "savefig.dpi": 300}


def canvas(height):
    fig = Figure(figsize=(7.16, height), layout="constrained")
    FigureCanvasAgg(fig)
    return fig


def trajectory(view):
    fig = canvas(5.5)
    positions = [view.truth.reshape(-1, 3)]
    for history in view.tracks.values():
        positions.extend(points for _, points in track_paths(history))
    points = np.concatenate(positions) / 1000
    lo, hi = points.min(axis=0), points.max(axis=0)
    padding = np.maximum((hi - lo) * .04, .01)
    methods = ("Aircraft reference", UNPROTECTED, CONSENSUS, FUSION)
    for i, method in enumerate(methods):
        ax = fig.add_subplot(2, 2, i + 1, projection="3d")
        for path in view.truth / 1000:
            ax.plot(*path.T, color="#545454", ls="--", lw=1.2)
        if i:
            for _, path in track_paths(view.tracks[method]):
                ax.plot(*(path / 1000).T, color=COLORS[i - 1], lw=1.1, marker=".", ms=1.5)
        ax.set(xlim=(lo[0]-padding[0], hi[0]+padding[0]), ylim=(lo[1]-padding[1], hi[1]+padding[1]),
               zlim=(lo[2]-padding[2], hi[2]+padding[2]), xlabel="East (km)", ylabel="North (km)",
               zlabel="Altitude (km)", title=f"({chr(97+i)})  {method}")
        ax.view_init(elev=23, azim=-56)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(mpl.ticker.MaxNLocator(4))
            axis.set_tick_params(pad=0)
            axis.labelpad = 1
    return fig


def scan_axis(ax, count, bounds):
    lo, hi = bounds
    ax.axvspan(lo - .5, hi + .5, color="#DAE4E9", alpha=.65, zorder=0)
    ax.set(xlim=(1, count), xticks=sorted({1, lo, (lo + hi) // 2, min(hi + 1, count), count}),
           xlabel="Scan")
    ax.grid(axis="y", alpha=.22)


def timeline(view):
    fig = canvas(2.85)
    ax = fig.subplots()
    x = np.arange(1, len(view.radar_trust) + 1)
    compromised = (view.radar_labels == 0).any(axis=0)
    for j, name in enumerate(view.names):
        label = name.replace("_", " ") + (" *" if compromised[j] else "")
        ax.plot(x, view.radar_trust[:, j], color=COLORS[j], marker=MARKERS[j], ms=3.4,
                markevery=(j, len(view.names)), lw=1.15, label=label)
    scan_axis(ax, len(x), view.bounds)
    ax.set(ylabel="Predicted radar trust", ylim=(-.055, 1.055),
           title="Station trust during NodeCollusion")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, .5), ncols=1,
              title="* Affected station", frameon=False)
    return fig


def attention(view):
    i = sum(view.bounds) // 2 - 1
    fig = canvas(3.1)
    topology, weights = fig.subplots(1, 2)
    owners = view.owners[i]
    centers, points = station_layout(owners, len(view.names))
    (sources, targets), observes = view.attention[OBSERVES]
    topology.add_collection(LineCollection(np.stack((centers[sources], points[targets]), axis=1),
                                            colors="#94A1A8", linewidths=.7 * observes))
    cmap = {"cmap": "viridis", "vmin": 0, "vmax": 1, "edgecolors": "#303438", "linewidths": .4}
    dots = topology.scatter(*points.T, c=view.detection_trust[i], s=22, **cmap)
    topology.scatter(*centers.T, c=view.radar_trust[i], s=46, marker="s", **cmap)
    names = [str(n).replace("mobile_", "m. ") + (" *" if label == 0 else "")
             for n, label in zip(view.names, view.radar_labels[i])]
    for (x, y), name in zip(centers, names):
        topology.text(x, y + .42, name, ha="center", fontsize=8)
    topology.set(xlim=(-1.55, 1.55), ylim=(-1.4, 1.55), aspect="equal", title="(a)  Station and report trust")
    topology.axis("off")
    fig.colorbar(dots, ax=topology, orientation="horizontal", shrink=.77, aspect=32, label="Predicted trust")
    (source, _), alpha = view.attention[ASSOCIATES]
    for j in range(len(names)):
        values = np.sort(alpha[owners[source] == j])
        if not len(values):
            continue
        offset = np.linspace(-.17, .17, len(values))
        weights.scatter(values, j + offset, marker=MARKERS[j], color=COLORS[j], s=10, alpha=.8)
    weights.set(yticks=np.arange(len(names)), yticklabels=names, xlim=(-.025, 1.025),
                xlabel="Incoming-normalized coefficient",
                title="(b)  Cross-station report attention")
    weights.invert_yaxis()
    weights.grid(axis="x", alpha=.23)
    fig.suptitle(f"NodeCollusion  ·  Scan {i + 1}  ·  * Affected station", fontsize=10)
    return fig


def temporal(curves, bounds, n):
    fig = canvas(2.85)
    ax = fig.subplots()
    for (name, values), color, marker in zip(curves.items(), (COLORS[0], COLORS[2]), ("o", "^")):
        ax.plot(np.arange(len(values)) + 1, values, label=name, color=color, marker=marker,
                markevery=5, ms=3, lw=1.45)
    scan_axis(ax, len(values), bounds)
    ax.set(ylabel="Mean OSPA (m)", ylim=(0, None), title=f"Held-out anomaly episodes (n = {n})")
    ax.legend(frameon=False)
    return fig


def read_table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def benchmark(results):
    nominal = read_table(results / "benchmark_summary.csv")
    sweep = read_table(results / "severity_sweep.csv")
    fig = canvas(3.6)
    bars, levels = fig.subplots(1, 2)
    ftr_axis = bars.twinx()
    ftr_axis.spines["right"].set_visible(True)
    indices = np.arange(len(nominal))
    width = .36
    labels = ("EKF", "Consensus", "1D-CNN", "Static GAT", "ST-GAT")
    methods = (UNPROTECTED, CONSENSUS, "Single-Radar 1D-CNN", "Static GAT", FUSION)
    by_method = {row["method"]: row for row in nominal}
    if set(by_method) != set(methods):
        raise ValueError("Expected a nominal benchmark for each of the five methods")
    for ax, offset, metric, unit, color, hatch in (
            (bars, -width/2, "anomaly_window_ospa_m", "OSPA (m)", COLORS[0], ""),
            (ftr_axis, width/2, "anomaly_window_ftr_pct", "FTR (%)", COLORS[1], "///")):
        ax.bar(indices + offset, [float(by_method[m][metric]) for m in methods], width, color=color,
               hatch=hatch, edgecolor="white", lw=.45)
        ax.set_ylabel(unit, color=color)
        ax.tick_params(axis="y", colors=color)
    bars.set(xticks=indices, xticklabels=labels, title="(a)  Nominal severity")
    bars.tick_params(axis="x", rotation=35)
    method_colors = (COLORS[0], COLORS[1], COLORS[4], COLORS[3], COLORS[2])
    for j, method in enumerate(methods):
        rows = sorted((r for r in sweep if r["method"] == method), key=lambda r: float(r["severity"]))
        x = [float(r["severity"]) for r in rows]
        levels.plot(x, [float(r["anomaly_window_ospa_m"]) for r in rows],
                    color=method_colors[j], marker=MARKERS[j], ms=4, label=labels[j], lw=1.4)
    levels.set(xticks=x, xticklabels=[f"{v:.2f}×" for v in x], ylabel="Mean OSPA (m)",
               xlabel="Scenario severity", ylim=(0, None), title="(b)  Paired severity replays")
    levels.grid(axis="y", alpha=.23)
    levels.legend(loc="upper center", bbox_to_anchor=(.5, -.22), ncol=3, frameon=False)
    return fig


def _init_worker():
    global _model
    _model = load_model()
    torch.set_num_threads(1)


def _episode_curve(path):
    episode, _, _ = read_episode(path)
    return {name: ospa_series(episode, tracks) for name, tracks in compare_filters(episode, _model).items()}


def generate(output=RESULTS / "figures", *, episodes=None, workers=None):
    """Default publication run uses every held-out anomaly episode."""
    episodes = test_partition() if episodes is None else episodes
    paths = [e.path for e in episodes if e.episode_class != EpisodeClass.Normal]
    exemplar = next(e for e in episodes if e.episode_class == EpisodeClass.NodeCollusion)
    model = load_model()
    view = replay(exemplar.path, model, paper=True)
    print(f"Representative NodeCollusion episode: {exemplar.path.name}", flush=True)
    workers = workers or load_train_config()["baselines"]["eval_workers"]
    workers = min(workers, len(paths)) if model.radar_scales.device.type == "cpu" else 1
    others = [p for p in paths if p != exemplar.path]
    samples = [view.ospa]
    if workers > 1:
        with ProcessPoolExecutor(workers, initializer=_init_worker) as pool:
            samples.extend(tqdm(pool.map(_episode_curve, others), total=len(others), unit="ep"))
    else:
        for path in tqdm(others, unit="ep"):
            ep, _, _ = read_episode(path)
            samples.append({n: ospa_series(ep, h) for n, h in compare_filters(ep, model).items()})
    curves = {m: np.mean([s[m] for s in samples], axis=0) for m in (UNPROTECTED, FUSION)}
    lo, hi = view.bounds
    for method, values in curves.items():
        print(f"{method}, scans {lo}–{hi}: {values[lo-1:hi].mean():.2f} m mean OSPA")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE), TemporaryDirectory(dir=output) as staging:
        figures = (trajectory(view), timeline(view), attention(view), temporal(curves, view.bounds, len(samples)),
                   benchmark(RESULTS))
        for name, fig in zip(NAMES, figures, strict=True):
            for ext in ("pdf", "png"):
                fig.savefig(Path(staging) / f"{name}.{ext}", dpi=300)
        for path in Path(staging).iterdir():
            path.replace(output / path.name)
    return curves


if __name__ == "__main__":
    generate()

