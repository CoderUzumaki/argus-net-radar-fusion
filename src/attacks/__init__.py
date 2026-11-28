"""Coordinated anomaly models for simulated civil-radar episodes."""

from src.simulator.episode_runner import DetectionSources, Episode

from .base_attack import EpisodeClass, LabeledEpisode, Normal
from .ghost_injection import GhostInjection
from .node_collusion import NodeCollusion
from .sync_rgpo import SyncRGPO


_ATTACKS = {attack.episode_class: attack for attack in (Normal, GhostInjection, SyncRGPO, NodeCollusion)}


def apply_attack(clean: Episode, sources: DetectionSources, episode_class: EpisodeClass,
                 seed: int, settings: dict, radar: dict) -> LabeledEpisode:
    """Transform an already simulated episode and return observations plus separate labels."""
    return _ATTACKS[episode_class](settings, radar).apply(clean, sources, seed)
