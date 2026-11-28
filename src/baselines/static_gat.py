"""Single-scan heterogeneous GATv2 using only current spatial observations."""

import torch
from torch import nn
from torch_geometric.utils import scatter

from src.attacks.base_attack import EpisodeClass
from src.graph.graph_builder import ASSOCIATES, OBSERVES
from src.models.st_gat import SpatialEncoder


class StaticGAT(SpatialEncoder):
    def __init__(self, config):
        options = config["baselines"]
        spatial = options["static_dim"]
        super().__init__({**config["model"], "spatial_dim": spatial,
                          "attention_heads": options["static_heads"],
                          "spatial_layers": options["static_layers"]}, [OBSERVES, ASSOCIATES])
        self.station_head = nn.Linear(2 * spatial, 1)
        self.detection_head = nn.Linear(2 * spatial, 1)
        self.attack_head = nn.Sequential(nn.Linear(2 * spatial, spatial), nn.GELU(),
                                         nn.Linear(spatial, len(EpisodeClass)))

    def forward(self, graphs):
        radar, detection = self.encode_spatial(graphs)
        station, rows = graphs[OBSERVES].edge_index
        local = scatter(detection[rows], station, dim=0, dim_size=len(radar), reduce="mean")
        context = torch.cat((radar, local), dim=-1)
        pooled = scatter(context, graphs["radar"].batch, dim=0, dim_size=graphs.num_graphs, reduce="mean")
        joined = torch.cat((detection[rows], local[station]), dim=-1)
        return self.attack_head(pooled), self.station_head(context).flatten(), self.detection_head(joined).flatten()
