"""Joint attack classification, trust supervision and temporal consistency."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.graph.dataset import WindowLabels
from src.graph.graph_builder import load_train_config
from src.models.st_gat import STGATOutput


class STGATLoss(nn.Module):
    def __init__(self, settings: dict | None = None):
        super().__init__()
        settings = load_train_config()["loss"] if settings is None else settings
        self.trust_weight = settings["trust_weight"]
        self.smoothness_weight = settings["smoothness_weight"]
        self.untrusted_weight = settings["untrusted_weight"]

    def _trust_bce(self, logits: Tensor, targets: Tensor) -> tuple[Tensor, Tensor]:
        weights = torch.where(targets == 0, self.untrusted_weight, 1.0)
        losses = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        return (losses * weights).sum(), weights.sum()

    def forward(self, output: STGATOutput, labels: WindowLabels, detection_pairs: Tensor) -> Tensor:
        return self.reduce(*self.statistics(output, labels, detection_pairs))

    def statistics(self, output: STGATOutput, labels: WindowLabels, detection_pairs: Tensor) -> tuple[Tensor, Tensor]:
        """Return each loss numerator and normalizer for aggregation across batches."""
        # The archive's episode class is observable only during the shared evaluation interval.
        attack_losses = F.cross_entropy(output.attack_logits, labels.episode_class, reduction="none")
        active = labels.in_evaluation_window
        attack = (attack_losses * active).sum()
        radar, radar_weight = self._trust_bce(output.radar_logits, labels.radar_trust)
        detection, detection_weight = self._trust_bce(output.detection_logits, labels.detection_trust)

        radar_change = output.radar_trust - output.previous_radar_logits.sigmoid()
        previous, current = detection_pairs
        detection_change = output.detection_trust[current] - output.previous_detection_logits[previous].sigmoid()
        count = radar_change.numel() + detection_change.numel()
        smoothness = radar_change.square().sum() + detection_change.square().sum()
        norms = torch.stack((active.sum(), radar_weight, detection_weight, radar_weight.new_tensor(count)))
        return torch.stack((attack, radar, detection, smoothness)), norms

    def reduce(self, losses: Tensor, norms: Tensor) -> Tensor:
        attack, radar, detection, smoothness = losses / norms.clamp_min(1)
        trust = (radar + detection) / (1 + (norms[2] > 0))
        return attack + self.trust_weight * trust + self.smoothness_weight * smoothness
