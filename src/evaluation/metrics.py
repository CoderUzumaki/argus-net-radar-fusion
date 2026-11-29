"""Tracking, attack classification, detection delay and trust-ranking metrics."""

from dataclasses import dataclass, fields

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from src.simulator.airspace import Trajectory


@dataclass(frozen=True)
class TrackingErrors:
    ospa_sum_m: float = 0.0
    scan_count: int = 0
    squared_position_error_m2: float = 0.0
    matched_count: int = 0
    squared_reported_error_m2: float = 0.0
    reported_count: int = 0
    squared_velocity_error: float = 0.0
    false_count: int = 0
    reports_without_truth: int = 0

    def __add__(self, other: "TrackingErrors") -> "TrackingErrors":
        return TrackingErrors(*(getattr(self, f.name) + getattr(other, f.name) for f in fields(self)))

    @property
    def velocity_rmse_m_s(self):
        return (self.squared_velocity_error / self.matched_count)**0.5 if self.matched_count else np.nan

    @property
    def false_track_rate_pct(self):
        """Fraction of confirmed track-scans without a distinct aircraft inside the OSPA cutoff."""
        total = self.reported_count + self.reports_without_truth
        return 100 * self.false_count / total if total else np.nan

    @property
    def mean_ospa_m(self) -> float:
        return self.ospa_sum_m / self.scan_count if self.scan_count else np.nan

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
    matched_count = reported_count = false_count = reports_without_truth = 0
    squared_velocity_error = 0.0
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
        if len(rows):
            velocities = np.array([a.states[i, 1::2] for a in truth])
            estimated_velocity = np.array([state[1::2] for state in estimates[i].values()])
            squared_velocity_error += float(np.sum((velocities[rows] - estimated_velocity[cols])**2))
        valid = distances <= ospa_cutoff_m
        match_rows, match_cols = linear_sum_assignment(~valid)
        false_count += len(estimated) - int(valid[match_rows, match_cols].sum())
        if len(actual):
            reported_count += len(estimated)
            squared_reported_error += float(squared.min(axis=0).sum())
        else:
            reports_without_truth += len(estimated)
        costs = np.minimum(distances, ospa_cutoff_m)**ospa_order
        rows, cols = linear_sum_assignment(costs)
        cardinality = abs(len(actual) - len(estimated)) * ospa_cutoff_m**ospa_order
        ospa_sum += ((costs[rows, cols].sum() + cardinality) / larger)**(1 / ospa_order)
    return TrackingErrors(float(ospa_sum), len(scan_indices), squared_error, matched_count,
                          squared_reported_error, reported_count, squared_velocity_error, false_count,
                          reports_without_truth)


def trust_metrics(labels, trust):
    """Trust uses honest=1 as in Phase 3. Also report AP with anomalous reports positive."""
    labels = np.asarray(labels)
    trust = np.asarray(trust)
    if np.unique(labels).size < 2:
        return np.nan, np.nan, np.nan
    return (roc_auc_score(labels, trust), average_precision_score(labels, trust),
            average_precision_score(1 - labels, 1 - trust))


def attack_macro_f1(truth, prediction, classes):
    return f1_score(truth, prediction, average="macro", labels=list(classes), zero_division=0)


def time_to_detect(predicted_classes, first_scan, last_scan):
    """Delay to any alarm in the inclusive one-based attack window. None denotes a miss."""
    alarms = np.flatnonzero(np.asarray(predicted_classes)[first_scan - 1:last_scan] != 0)
    return int(alarms[0]) if alarms.size else None
