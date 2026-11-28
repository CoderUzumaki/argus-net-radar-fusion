"""Translate shared simulated aircraft tracks before spherical reprojection."""

from dataclasses import replace

import numpy as np

from .base_attack import BaseAttack, EpisodeClass, project, shared_aircraft


class NodeCollusion(BaseAttack):
    episode_class = EpisodeClass.NodeCollusion

    def edits(self, clean, sources, window, rng):
        bias = np.asarray(self.settings["node_collusion"]["spatial_bias_m"], dtype=float)
        pair, common = max(shared_aircraft(sources, window, rng),
                           key=lambda candidate: sum(map(len, candidate[1])), default=((), []))
        if not any(common):
            raise ValueError("Node collusion needs two stations with shared aircraft")

        for i, aircraft in zip(window, common, strict=True):
            edits = {name: [] for name in pair}
            for name in pair:
                station = clean.scans[i][name]
                for index, source in enumerate(sources[i][name]):
                    if source not in aircraft:
                        continue
                    state = clean.truth[source].states[i]
                    original = project(state[::2], state[1::2], station)
                    shifted = project(state[::2] + bias, state[1::2], station)
                    report = station.detections[index]
                    # Keep the receiver's noise realization in the four measurement channels.
                    measurement = report.measurement + (shifted - original)
                    measurement[1] = (measurement[1] + np.pi) % (2 * np.pi) - np.pi
                    edits[name].append((index, replace(report, measurement=measurement)))
            yield edits
