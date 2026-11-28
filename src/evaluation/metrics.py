"""Position and cardinality errors for multi-aircraft tracking."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from src.simulator.airspace import Trajectory


@dataclass(frozen=True)
class TrackingErrors:
    ospa_sum_m: float = 0.0
    scan_count: int = 0
    squared_position_error_m2: float = 0.0
    matched_count: int = 0
    squared_reported_error_m2: float = 0.0
    reported_count: int = 0

    def __add__(self, other: "TrackingErrors") -> "TrackingErrors":
        return TrackingErrors(self.ospa_sum_m + other.ospa_sum_m,
                              self.scan_count + other.scan_count,
                              self.squared_position_error_m2 + other.squared_position_error_m2,
                              self.matched_count + other.matched_count,
                              self.squared_reported_error_m2 + other.squared_reported_error_m2,
                              self.reported_count + other.reported_count)

    @property
    def mean_ospa_m(self) -> float:
        return self.ospa_sum_m / self.scan_count

    @property
    def position_rmse_m(self) -> float:
        return (self.squared_position_error_m2 / self.matched_count)**0.5 if self.matched_count else np.nan

    @property
    def all_track_position_rmse_m(self) -> float:
        if not self.reported_count:
            return np.nan
        return (self.squared_reported_error_m2 / self.reported_count)**0.5


def tracking_errors(truth: list[Trajectory], estimates: list[dict], scan_indices: range,
                    ospa_order: float, ospa_cutoff_m: float) -> TrackingErrors:
    """Score OSPA, matched 3D RMSE, and every reported track against its nearest aircraft."""
    if ospa_order < 1 or ospa_cutoff_m <= 0:
        raise ValueError("OSPA requires order >= 1 and a positive cutoff")
    ospa_sum = squared_error = squared_reported_error = 0.0
    matched_count = reported_count = 0
    for i in scan_indices:
        actual = np.asarray([aircraft.states[i, ::2] for aircraft in truth]).reshape(-1, 3)
        estimated = np.asarray([state[::2] for state in estimates[i].values()]).reshape(-1, 3)
        larger = max(len(actual), len(estimated))
        if not larger:
            continue
        distances = cdist(actual, estimated)
        squared = distances**2
        rows, cols = linear_sum_assignment(squared)
        squared_error += float(squared[rows, cols].sum())
        matched_count += len(rows)
        if len(actual):
            squared_reported_error += float(squared.min(axis=0).sum())
            reported_count += len(estimated)
        costs = np.minimum(distances, ospa_cutoff_m)**ospa_order
        rows, cols = linear_sum_assignment(costs)
        cardinality = abs(len(actual) - len(estimated)) * ospa_cutoff_m**ospa_order
        ospa_sum += ((costs[rows, cols].sum() + cardinality) / larger)**(1 / ospa_order)
    return TrackingErrors(float(ospa_sum), len(scan_indices), squared_error, matched_count,
                          squared_reported_error, reported_count)
