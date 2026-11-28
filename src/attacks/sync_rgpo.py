"""Apply a synchronized quadratic range perturbation to simulated reports."""

from collections import Counter
from dataclasses import replace

from .base_attack import BaseAttack, EpisodeClass, shared_aircraft


class SyncRGPO(BaseAttack):
    episode_class = EpisodeClass.SyncRGPO

    def edits(self, clean, sources, window, rng):
        drag = self.settings["sync_rgpo"]["drag_acceleration_m_s2"]
        if drag <= 0:
            raise ValueError("Range drag acceleration must be positive")
        candidates = []
        for pair, common in shared_aircraft(sources, window, rng):
            counts = Counter(aircraft for scan in common for aircraft in scan)
            candidates.extend((count, pair, aircraft) for aircraft, count in counts.items())
        if not candidates:
            raise ValueError("Synchronized range drag needs a shared aircraft")
        rng.shuffle(candidates)
        _, stations, target = max(candidates, key=lambda candidate: candidate[0])
        start_time = clean.times_s[window.start]

        for i in window:
            elapsed = clean.times_s[i] - start_time
            offset = 0.5 * drag * elapsed**2
            edits = {name: [] for name in stations}
            if all(target in sources[i][name] for name in stations):
                for name in stations:
                    index = sources[i][name].index(target)
                    report = clean.scans[i][name].detections[index]
                    measurement = report.measurement.copy()
                    measurement[0] += offset
                    # Other fields describe the original return, including the unshifted Doppler.
                    edits[name].append((index, replace(report, measurement=measurement)))
            yield edits
