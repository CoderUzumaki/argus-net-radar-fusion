"""Train spatial/temporal baselines and run paired, closed-loop civil radar benchmarks."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from inspect import getsource
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch
from tqdm import tqdm
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.attacks import EpisodeClass, apply_attack
from src.attacks.base_attack import DEFAULT_ATTACKS
from src.baselines import geometric_consensus, unprotected_ekf
from src.baselines.single_radar_cnn import SingleRadarCNN
from src.baselines.static_gat import StaticGAT
from src.evaluation.metrics import TrackingErrors, tracking_errors
from src.fusion import trust_ekf
from src.graph.dataset import read_observations, split_episodes
from src.graph.graph_builder import GraphBuilder, load_train_config
from src.models.st_gat import STGAT
from src.simulator.airspace import DEFAULT_SCENARIO, Trajectory
from src.simulator.episode_runner import run_episode_with_sources


ROOT = Path(__file__).resolve().parents[1]
BASELINES = {"single_radar_cnn": SingleRadarCNN, "static_gat": StaticGAT}
METHODS = ("Unprotected EKF", "Geometric Consensus", "Single-Radar 1D-CNN", "Static GAT",
           "ST-GAT Trust Fusion")


def training_example(info, builder):
    with np.load(info.path, allow_pickle=False) as data:
        scans, _, _ = read_observations(data)
        graphs = Batch.from_data_list([builder.spatial_scan(scan) for scan in scans])
        lo, hi = data["evaluation_scan_bounds"]
        window = slice(lo - 1, hi)
        targets = torch.full((hi - lo + 1,), info.episode_class, dtype=torch.long)
        radar = torch.tensor(data["per_radar_trust_gt"].ravel(), dtype=torch.float32)
        detection = torch.tensor(data["per_detection_trust_gt"], dtype=torch.float32)
    return graphs, window, targets, radar, detection


def fit_baselines(episodes, config, device, cache_dir=None):
    """One episode per optimizer step keeps all radar time series aligned and causal."""
    signature = sha256(repr(config).encode())
    for component in (training_example, fit_baselines, *BASELINES.values()):
        signature.update(getsource(component).encode())
    for info in episodes:
        signature.update(info.path.name.encode())
        signature.update(info.path.read_bytes())
    cache_key = signature.hexdigest()
    models = {name: cls(config).to(device) for name, cls in BASELINES.items()}
    optimizers = {}
    for name, model in models.items():
        path = cache_dir / f"{name}.pt" if cache_dir else None
        if path and path.is_file():
            saved = torch.load(path, map_location=device, weights_only=True)
            if saved["training_signature"] == cache_key:
                model.load_state_dict(saved["model_state_dict"])
                print(f"Loaded {path.name} ({len(episodes)} training episodes)", flush=True)
                continue
        optimizers[name] = torch.optim.AdamW(model.parameters(), lr=config["training"]["learning_rate"],
                                             weight_decay=config["training"]["weight_decay"])
    if optimizers:
        builder = GraphBuilder(config["graph"])
        examples = [training_example(info, builder) for info in tqdm(episodes, desc="Training graphs", unit="ep")]
        rng = np.random.default_rng(config["dataset"]["seed"])
        for epoch in range(config["baselines"]["epochs"]):
            order = rng.permutation(len(examples))
            for index in tqdm(order, desc=f"Baseline epoch {epoch + 1}", unit="ep"):
                graphs, window, targets, radar, detection = examples[index]
                graphs = graphs.to(device)
                for name, optimizer in optimizers.items():
                    classes, station, reports = models[name](graphs)
                    loss = F.cross_entropy(classes[window], targets.to(device))
                    for logits, gold in ((station, radar), (reports, detection)):
                        if gold.numel():
                            gold = gold.to(device)
                            weight = torch.where(gold == 0, config["loss"]["untrusted_weight"], 1.0)
                            bce = F.binary_cross_entropy_with_logits(logits, gold, weight=weight, reduction="sum")
                            loss = loss + config["loss"]["trust_weight"] * bce / (2 * weight.sum())
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(models[name].parameters(), config["training"]["gradient_clip"],
                                                   error_if_nonfinite=True)
                    optimizer.step()
                graphs.cpu()
        if cache_dir:
            cache_dir.mkdir(exist_ok=True, parents=True)
            for name in optimizers:
                with NamedTemporaryFile(dir=cache_dir, suffix=".tmp", delete=False) as file:
                    temporary = Path(file.name)
                try:
                    torch.save({"model_state_dict": models[name].state_dict(), "training_signature": cache_key,
                                "train_episode_count": len(episodes), "epochs": config["baselines"]["epochs"]},
                               temporary)
                    temporary.replace(cache_dir / f"{name}.pt")
                finally:
                    temporary.unlink(missing_ok=True)
    return {name: model.eval() for name, model in models.items()}


@dataclass
class Prediction:
    tracks: list
    classes: np.ndarray | None
    radar: np.ndarray
    reports: np.ndarray


@torch.inference_mode()
def evaluate_methods(scans, times, models, builder, config, device):
    """Track from observations alone. Each method owns its filter and lifecycle."""
    spatial = [builder.spatial_scan(scan) for scan in scans]
    batch = Batch.from_data_list(spatial).to(device)
    counts = np.array([sum(len(r.detections) for r in scan.values()) for scan in scans])
    shape = (len(scans), len(scans[0]))
    results = [Prediction(unprotected_ekf.track_scans(scans, times, likelihood_assignment=True), None, np.ones(shape),
                          np.ones(counts.sum()))]

    tracks, radar_trust, report_trust = geometric_consensus.track_scans(scans, times, spatial, config["baselines"])
    results.append(Prediction(tracks, None, radar_trust, report_trust))

    for name in BASELINES:
        classes, radar, detection = models[name](batch)
        reports = detection.sigmoid().cpu().numpy()
        trust = [trust_ekf.station_scores(s, tau) for s, tau in zip(scans, np.split(reports, counts.cumsum()[:-1]))]
        results.append(Prediction(trust_ekf.track_scans(scans, times, trust), classes.argmax(1).cpu().numpy(),
                                  radar.sigmoid().cpu().numpy().reshape(shape), reports))

    # Feedback is causal: predict, build observable features, infer trust, then update.
    tracker = trust_ekf.CentralizedEKF()
    prior_features = None
    lagged, summaries = {}, []
    classes, radar_trust, report_trust, tracks = [], [], [], []
    for i, (scan, time_s) in enumerate(zip(scans, times)):
        tracker.predict(time_s)
        dt = time_s - times[i - 1] if i else None
        graph, prior_features = builder.build_scan(scan, tracker.prior_innovations(scan), lagged,
                                                   prior_features, dt)
        output, summaries = models["stgat"].predict_scan(graph.to(device), summaries)
        cls, radar, detection = output
        reports = detection.sigmoid().cpu().numpy()
        confirmed, lagged = tracker.update(scan, trust_ekf.station_scores(scan, reports), diagnostics_needed=True)
        tracks.append(confirmed)
        classes.append(int(cls.argmax()))
        radar_trust.append(radar.sigmoid().cpu().numpy())
        report_trust.append(reports)
    results.append(Prediction(tracks, np.array(classes), np.stack(radar_trust), np.concatenate(report_trust)))
    return results


@dataclass
class Reference:
    truth: list
    bounds: tuple
    label: int
    radar: np.ndarray
    reports: np.ndarray


@dataclass
class EpisodeScores:
    full: TrackingErrors
    active: TrackingErrors
    classes: np.ndarray | None
    label: int
    delay: int | None
    trust: np.ndarray
    gold: np.ndarray
    mask: np.ndarray
    ghost_confirmed: bool | None


def score(scans, predictions, ref, evaluation):
    from src.evaluation.metrics import time_to_detect
    from src.simulator.radar_network import spherical_to_cartesian
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    lo, hi = ref.bounds
    window = range(lo - 1, hi)
    active = np.zeros(len(scans), dtype=bool)
    active[lo - 1:hi] = True
    counts = [sum(len(r.detections) for r in scan.values()) for scan in scans]
    mask = np.concatenate((np.repeat(active, ref.radar.shape[1]), np.repeat(active, counts)))
    gold = np.concatenate((ref.radar.ravel(), ref.reports)).astype(np.uint8)
    ghosts = {}
    if ref.label == EpisodeClass.GhostInjection:
        for i, flags in zip(window, np.split(ref.reports, np.cumsum(counts)[:-1])[lo - 1:hi]):
            positions = [spherical_to_cartesian(d.measurement[:3], r.position_m)
                         for r, labels in zip(scans[i].values(), trust_ekf.station_scores(scans[i], flags).values())
                         for d, honest in zip(r.detections, labels) if not honest]
            if positions:
                ghosts[i] = np.mean(positions, axis=0)
    results = []
    for pred in predictions:
        confirmed = None
        if ghosts:
            confirmed = False
            for i, phantom in ghosts.items():
                actual = [a.states[i, ::2] for a in ref.truth] + [phantom]
                tracks = np.asarray([s[::2] for s in pred.tracks[i].values()]).reshape(-1, 3)
                costs = cdist(actual, tracks)
                rows, cols = linear_sum_assignment(np.minimum(costs, evaluation["ospa_cutoff_m"]))
                if np.any((rows == len(ref.truth)) & (costs[rows, cols] < evaluation["ospa_cutoff_m"])):
                    confirmed = True
                    break
        full = tracking_errors(ref.truth, pred.tracks, range(len(scans)), **evaluation)
        anomaly = tracking_errors(ref.truth, pred.tracks, window, **evaluation) if ref.label else TrackingErrors()
        classes = None if pred.classes is None else pred.classes[active]
        delay = time_to_detect(pred.classes, lo, hi) if ref.label and classes is not None else None
        trust = np.concatenate((pred.radar.ravel(), pred.reports)).astype(np.float32)
        results.append(EpisodeScores(full, anomaly, classes, ref.label, delay, trust, gold, mask, confirmed))
    return results


def stress_settings(settings, level):
    """Scale the existing offline simulator's RCS, drag acceleration and translation."""
    return {**settings,
            "ghost_injection": {**settings["ghost_injection"],
                                "rcs_m2": settings["ghost_injection"]["rcs_m2"] * level},
            "sync_rgpo": {**settings["sync_rgpo"], "drag_acceleration_m_s2":
                          settings["sync_rgpo"]["drag_acceleration_m_s2"] * level},
            "node_collusion": {**settings["node_collusion"], "spatial_bias_m":
                               np.asarray(settings["node_collusion"]["spatial_bias_m"]) * level}}


def observation_digest(scans, times, ref):
    """Reuse an evaluated replay only when observations, truth and scoring sidecars match."""
    digest = sha256()
    for array in (times, np.stack([t.states for t in ref.truth]), ref.bounds, [ref.label], ref.radar, ref.reports):
        digest.update(np.ascontiguousarray(array))
    for scan in scans:
        for name, r in scan.items():
            digest.update(str(name).encode())
            digest.update(r.position_m.tobytes())
            digest.update(r.velocity_m_s.tobytes())
            digest.update(np.int64(len(r.detections)).tobytes())
            for d in r.detections:
                digest.update(d.measurement.tobytes())
                digest.update(d.variance.tobytes())
                digest.update(np.float64(d.snr).tobytes())
    return digest.digest()


def init_evaluation(config, stgat_config, weights, device_name):
    global runtime
    device = torch.device(device_name)
    torch.set_num_threads(1)
    models = {name: cls(config) for name, cls in BASELINES.items()}
    models["stgat"] = STGAT(stgat_config)
    for name, model in models.items():
        model.load_state_dict(weights[name])
        model.to(device).eval()
    attacks = yaml.safe_load(DEFAULT_ATTACKS.read_text(encoding="utf-8"))
    scenario = yaml.safe_load(DEFAULT_SCENARIO.read_text(encoding="utf-8"))
    runtime = config, device, models, GraphBuilder(config["graph"]), attacks, scenario["radar"]


def evaluate_episode(info):
    config, device, models, builder, settings, radar = runtime
    with np.load(info.path, allow_pickle=False) as data:
        scans, times, _ = read_observations(data)
        seed = int(data["seed"])
        # Only the state arrays are needed to score archived trajectories.
        truth = [Trajectory("", np.nan, states) for states in data["truth_states"].transpose(1, 0, 2)]
        ref = Reference(truth, tuple(data["evaluation_scan_bounds"]), info.episode_class,
                        data["per_radar_trust_gt"], data["per_detection_trust_gt"])
    cache = {}

    def evaluate(scans, times, ref):
        key = observation_digest(scans, times, ref)
        if key not in cache:
            predictions = evaluate_methods(scans, times, models, builder, config, device)
            cache[key] = score(scans, predictions, ref, settings["evaluation"])
        return cache[key]

    outcomes = {"archive": evaluate(scans, times, ref)}
    clean, sources = run_episode_with_sources(seed)
    for level in config["baselines"]["severity_levels"]:
        labeled = apply_attack(clean, sources, EpisodeClass(ref.label), seed, stress_settings(settings, level), radar)
        gold = np.concatenate([labels for scan in labeled.per_detection_trust_gt for labels in scan.values()])
        fresh = Reference(clean.truth, tuple(settings["active_scans"]), ref.label, labeled.per_radar_trust_gt, gold)
        outcomes[level] = evaluate(labeled.episode.scans, clean.times_s, fresh)
    return outcomes


def summarize(episodes, level):
    from src.evaluation.metrics import attack_macro_f1, trust_metrics

    rows = []
    for m, method in enumerate(METHODS):
        scores = [e[level][m] for e in episodes]
        full = sum((s.full for s in scores), TrackingErrors())
        active = sum((s.active for s in scores), TrackingErrors())
        gold = np.concatenate([s.gold for s in scores])
        trust = np.concatenate([s.trust for s in scores])
        mask = np.concatenate([s.mask for s in scores])
        row = {"method": method, "episodes": len(scores), "anomaly_episodes": sum(s.label != 0 for s in scores),
               "full_ospa_m": full.mean_ospa_m, "anomaly_window_ospa_m": active.mean_ospa_m,
               "anomaly_window_position_rmse_m": active.position_rmse_m,
               "anomaly_window_velocity_rmse_m_s": active.velocity_rmse_m_s,
               "anomaly_window_ftr_pct": active.false_track_rate_pct}
        ghosts = [s.ghost_confirmed for s in scores if s.ghost_confirmed is not None]
        row["ghost_episodes_suppressed_pct"] = 100 * (1 - np.mean(ghosts)) if ghosts else np.nan
        for prefix, sample in (("full", slice(None)), ("attack_window", mask)):
            auc, ap, anomaly_ap = trust_metrics(gold[sample], trust[sample])
            row.update({f"{prefix}_trust_auroc": auc, f"{prefix}_trust_auprc": ap,
                        f"{prefix}_untrusted_auprc": anomaly_ap})
        macro_f1 = ttd = detected_pct = np.nan
        if scores[0].classes is not None:
            labels = np.concatenate([np.full(len(s.classes), s.label) for s in scores])
            macro_f1 = attack_macro_f1(labels, np.concatenate([s.classes for s in scores]), EpisodeClass)
            detected = [s.delay for s in scores if s.delay is not None]
            if detected:
                ttd = np.mean(detected)
            if row["anomaly_episodes"]:
                detected_pct = 100 * len(detected) / row["anomaly_episodes"]
        row.update(attack_macro_f1=macro_f1, ttd_detected_mean_scans=ttd, attacks_detected_pct=detected_pct)
        rows.append(row)
    reference = rows[0]["anomaly_window_ospa_m"]
    for row in rows:
        row["ospa_reduction_pct"] = 100 * (1 - row["anomaly_window_ospa_m"] / reference) if reference > 0 else np.nan
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if isinstance(v, float) and np.isnan(v) else v for key, v in row.items()})


def latex_table(nominal):
    columns = ["anomaly_window_ospa_m", "anomaly_window_position_rmse_m", "anomaly_window_velocity_rmse_m_s",
               "anomaly_window_ftr_pct", "attack_macro_f1", "attack_window_trust_auprc", "attack_window_untrusted_auprc",
               "ttd_detected_mean_scans"]
    lines = [r"\begin{tabular}{lrrrrrrrr}", r"\hline",
             r"Method & OSPA (m) & Pos. (m) & Vel. (m/s) & FTR (\%) & F1 & Trust AP & Anomaly AP & TTD \\", r"\hline"]
    for row in nominal:
        values = ["--" if np.isnan(row[k]) else format(row[k], ".5f" if "auprc" in k else ".3f")
                  for k in columns]
        lines.append(" & ".join([row["method"], *values]) + r" \\")
    lines.extend([r"\hline", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def export(out_dir, results, levels):
    out_dir.mkdir(parents=True, exist_ok=True)
    nominal = summarize(results, "archive")
    sweep = [{"severity": level, **row} for level in levels for row in summarize(results, level)]
    with TemporaryDirectory(dir=out_dir) as staging:
        directory = Path(staging)
        write_csv(directory / "benchmark_summary.csv", nominal)
        write_csv(directory / "severity_sweep.csv", sweep)
        (directory / "benchmark_table.tex").write_text(latex_table(nominal), encoding="utf-8")
        for artifact in directory.iterdir():
            artifact.replace(out_dir / artifact.name)
    for row in nominal:
        print(f'{row["method"]:22s}  anomaly-window OSPA {row["anomaly_window_ospa_m"]:.2f} m'
              f'  reduction {row["ospa_reduction_pct"]:.2f}%')


def main():
    config = load_train_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw_episodes")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "data/checkpoints/stgat_best.pt")
    parser.add_argument("--max-test-episodes", type=int)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.max_test_episodes is not None and args.max_test_episodes < 1:
        parser.error("--max-test-episodes must be positive")
    split = split_episodes(args.data_dir, config["dataset"])
    test = split["test"][:args.max_test_episodes]
    if not split["train"] or not test:
        parser.error("A nonempty train and test partition is required")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    stgat_config = checkpoint["config"]["model"]
    if checkpoint["config"]["graph"] != config["graph"]:
        parser.error("Checkpoint graph feature settings differ from the benchmark")
    torch.manual_seed(config["dataset"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(config["training"]["cpu_threads"])
    models = fit_baselines(split["train"], config, device, ROOT / "data/checkpoints")
    weights = {name: model.cpu().state_dict() for name, model in models.items()}
    weights["stgat"] = checkpoint["model_state_dict"]
    initargs = (config, stgat_config, weights, device.type)
    workers = min(config["baselines"]["eval_workers"], len(test)) if device.type == "cpu" else 1
    print(f"Testing {len(test)} held-out episodes and paired severity replays on {device}", flush=True)
    if workers == 1:
        init_evaluation(*initargs)
        results = list(tqdm(map(evaluate_episode, test), total=len(test), unit="ep"))
    else:
        with ProcessPoolExecutor(workers, initializer=init_evaluation, initargs=initargs) as pool:
            results = list(tqdm(pool.map(evaluate_episode, test), total=len(test), unit="ep"))
    export(args.out_dir, results, config["baselines"]["severity_levels"])


if __name__ == "__main__":
    main()
