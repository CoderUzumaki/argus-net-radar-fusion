"""Equal-trust reference tracker with the original hit-count lifecycle."""

from src.fusion.trust_ekf import RadarInnovations, run_filter
from src.simulator.airspace import DEFAULT_SCENARIO

__all__ = ["RadarInnovations", "track_scans"]


def track_scans(scans, times_s, config_path=DEFAULT_SCENARIO, *, innovations=None, likelihood_assignment=False):
    """Phase 1–3 callers retain their original minimum-distance assignment inside the gate."""
    return run_filter(scans, times_s, config_path, innovations=innovations,
                      likelihood_assignment=likelihood_assignment)
