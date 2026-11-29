"""One shared causal temporal CNN run independently at each radar."""

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import scatter

from src.attacks.base_attack import EpisodeClass
from src.graph.feature_extractor import DETECTION_DIM
from src.graph.graph_builder import OBSERVES


class SingleRadarCNN(nn.Module):
    def __init__(self, config):
        super().__init__()
        model, options = config["model"], config["baselines"]
        self.register_buffer("scales", torch.tensor(model["detection_scales"][:DETECTION_DIM - 1]))
        self.register_buffer("count_scale", torch.tensor(model["radar_scales"][3]))
        channels = options["cnn_channels"]
        self.kernel = options["cnn_kernel"]
        self.temporal = nn.Conv1d(2 * len(self.scales) + 1, channels, self.kernel)
        self.station_head = nn.Linear(channels, 1)
        self.attack_head = nn.Linear(channels, len(EpisodeClass))

    def forward(self, graphs):
        # One episode per batch, with identical radar order at every scan.
        station, rows = graphs[OBSERVES].edge_index
        radar = graphs["radar"].x
        reports = graphs["detection"].x[rows, :len(self.scales)] / self.scales
        reports = torch.cat((reports[:, :7], reports[:, 7:].log1p()), dim=-1)
        local = [scatter(reports, station, dim=0, dim_size=len(radar), reduce=op)
                 for op in ("mean", "max")]
        x = torch.cat((*local, radar[:, 3:4] / self.count_scale), dim=1)
        x = x.reshape(graphs.num_graphs, -1, x.size(1)).permute(1, 2, 0)
        hidden = F.gelu(self.temporal(F.pad(x, (self.kernel - 1, 0)))).permute(2, 0, 1)
        radar_logits = self.station_head(hidden).flatten()
        # Fuse local class votes only after each station has made its own prediction.
        return self.attack_head(hidden).mean(dim=1), radar_logits, radar_logits[station]
