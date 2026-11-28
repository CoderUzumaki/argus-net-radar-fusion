"""Count corroborating stations with compatible position and projected Doppler."""

from dataclasses import replace

import numpy as np

from src.baselines import unprotected_ekf
from src.fusion.trust_ekf import station_scores
from src.graph.graph_builder import ASSOCIATES, OBSERVES


def consensus_votes(graph, settings):
    source, target = graph[ASSOCIATES].edge_index.numpy()
    station = graph[OBSERVES].edge_index[0].numpy()
    distance, _, forward, reverse = graph[ASSOCIATES].edge_attr.numpy().T
    eligible = ((distance <= settings["consensus_radius_m"])
                & (np.maximum(forward, reverse) <= settings["consensus_doppler_m_s"]))
    votes = np.zeros((len(station), graph["radar"].num_nodes), dtype=bool)
    votes[target[eligible], station[source[eligible]]] = True
    return votes.sum(axis=1)


def track_scans(scans, times, spatial_graphs, settings):
    """Return equal-weight EKF tracks and the supporting vote fractions."""
    peer_threshold = settings["consensus_min_peer_radars"]
    selected, radar_trust, report_trust = [], [], []
    for scan, graph in zip(scans, spatial_graphs, strict=True):
        votes = consensus_votes(graph, settings)
        scores = station_scores(scan, np.minimum(1.0, votes / peer_threshold))
        radar_trust.append([float(s.mean()) if len(s) else 1.0 for s in scores.values()])
        report_trust.extend(scores.values())
        selected.append({name: replace(r, detections=[d for d, t in zip(r.detections, scores[name]) if t >= 1])
                         for name, r in scan.items()})
    tracks = unprotected_ekf.track_scans(selected, times, likelihood_assignment=True)
    return tracks, np.array(radar_trust), np.concatenate(report_trust)
