"""Consecutive-scan evidence for multi-radar track confirmation and deletion."""

from collections import deque
from dataclasses import dataclass, field


@dataclass
class TrackManager:
    settings: dict
    confirmed: bool = False
    history: deque = field(default_factory=deque)
    maintenance: deque = field(default_factory=deque)
    current: dict = field(default_factory=dict)

    def observe(self, radar, trust):
        if trust > 0:
            self.current[radar] = trust

    def finish_scan(self):
        """Return whether to keep the track, after all radars have contributed."""
        if self.confirmed:
            self.maintenance.append(sum(self.current.values()))
            self.current = {}
            window = self.settings["max_missed_scans"] + 1
            if len(self.maintenance) > window:
                self.maintenance.popleft()
            return len(self.maintenance) < window or sum(self.maintenance) >= self.settings["maintenance_trust"]
        window = self.settings["confirmation_scans"]
        self.history.append(self.current)
        if len(self.history) > window:
            self.history.popleft()
        keep = bool(self.current)
        if len(self.history) == window and all(self.history):
            stations = set().union(*self.history)
            total = sum(sum(scan.values()) for scan in self.history)
            self.confirmed = (len(stations) >= self.settings["min_radars"]
                              and total >= self.settings["confirmation_trust"])
        self.current = {}
        return keep
