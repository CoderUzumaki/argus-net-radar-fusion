"""Spatial heterogeneous attention followed by recurrent scan context."""

from dataclasses import dataclass
import warnings

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch, HeteroData
from torch_geometric.nn import GATv2Conv, HeteroConv
from torch_geometric.utils import scatter, softmax

from src.attacks.base_attack import EpisodeClass
from src.graph.dataset import ScanReadout, WindowBatch, pack_windows
from src.graph.feature_extractor import DETECTION_DIM, RADAR_DIM
from src.graph.graph_builder import EDGE_DIMS, OBSERVES, load_train_config


@dataclass
class STGATOutput:
    attack_logits: Tensor
    radar_logits: Tensor
    detection_logits: Tensor
    previous_radar_logits: Tensor
    previous_detection_logits: Tensor

    @property
    def radar_trust(self) -> Tensor:
        return self.radar_logits.sigmoid()

    @property
    def detection_trust(self) -> Tensor:
        return self.detection_logits.sigmoid()


class SpatialEncoder(nn.Module):
    def __init__(self, settings: dict, relations):
        super().__init__()
        self.relations = tuple(relations)
        spatial = settings["spatial_dim"]
        heads = settings["attention_heads"]
        dropout = settings["dropout"]
        if spatial % heads:
            raise ValueError("spatial_dim must be divisible by attention_heads")
        self.register_buffer("radar_scales", torch.tensor(settings["radar_scales"]))
        self.register_buffer("detection_scales", torch.tensor(settings["detection_scales"]))
        for relation in self.relations:
            name = relation[1]
            self.register_buffer(f"{name}_scales", torch.tensor(settings["edge_scales"][name]))

        self.radar_encoder = nn.Linear(RADAR_DIM, spatial)
        self.detection_encoder = nn.Linear(DETECTION_DIM, spatial)
        self.spatial_layers = nn.ModuleList()
        self.spatial_norms = nn.ModuleList()
        for _ in range(settings["spatial_layers"]):
            convolutions = {
                relation: GATv2Conv((spatial, spatial), spatial // heads, heads=heads, dropout=dropout,
                                    edge_dim=EDGE_DIMS[relation], add_self_loops=False, residual=True)
                for relation in self.relations
            }
            # Radars are sources in the defined relations. Their embeddings are carried
            # to each layer and appear directly in scan and trust readouts.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="There exist node types .*", category=UserWarning)
                self.spatial_layers.append(HeteroConv(convolutions, aggr="sum"))
            self.spatial_norms.append(nn.LayerNorm(spatial))

    def encode_spatial(self, graphs: HeteroData) -> tuple[Tensor, Tensor]:
        radar = F.gelu(self.radar_encoder(graphs["radar"].x / self.radar_scales))
        raw = graphs["detection"].x / self.detection_scales
        detection = F.gelu(self.detection_encoder(torch.cat((raw[:, :7], raw[:, 7:].log1p()), dim=1)))
        edge_attributes = {
            relation: (graphs[relation].edge_attr / getattr(self, f"{relation[1]}_scales")).log1p()
            for relation in self.relations
        }
        edges = graphs.edge_index_dict
        for layer, norm in zip(self.spatial_layers, self.spatial_norms, strict=True):
            updated = layer({"radar": radar, "detection": detection}, edges, edge_attr_dict=edge_attributes)
            detection = F.gelu(norm(updated["detection"]))
        return radar, detection


class STGAT(SpatialEncoder):
    def __init__(self, settings: dict | None = None):
        settings = load_train_config()["model"] if settings is None else settings
        super().__init__(settings, EDGE_DIMS)
        self.window_size = settings["temporal_window"]
        spatial = settings["spatial_dim"]
        temporal = settings["hidden_dim"]
        dropout = settings["dropout"]
        self.radar_pool = nn.Linear(spatial, 1)
        self.detection_pool = nn.Linear(spatial, 1)
        self.gru = nn.GRU(2 * spatial, temporal, num_layers=settings["gru_layers"], batch_first=True,
                          dropout=dropout if settings["gru_layers"] > 1 else 0.0)
        self.attack_head = nn.Sequential(nn.Linear(temporal, temporal), nn.GELU(), nn.Dropout(dropout),
                                         nn.Linear(temporal, len(EpisodeClass)))
        self.detection_head = nn.Sequential(nn.Linear(spatial + temporal, spatial), nn.GELU(), nn.Linear(spatial, 1))
        self.station_attention = nn.Linear(spatial, 1)
        self.radar_head = nn.Sequential(nn.Linear(2 * spatial + temporal, spatial), nn.GELU(), nn.Linear(spatial, 1))

    @staticmethod
    def _pool(values: Tensor, scores: Tensor, group: Tensor, size: int) -> Tensor:
        weights = softmax(scores, group, num_nodes=size)
        return scatter(values * weights, group, dim=0, dim_size=size, reduce="sum")

    def _trust(self, radar: Tensor, detection: Tensor, context: Tensor, readout: ScanReadout) -> tuple[Tensor, Tensor]:
        radar, detection = radar[readout.radar_rows], detection[readout.detection_rows]
        detection_input = torch.cat((detection, context[readout.detection_window]), dim=1)
        detection_logits = self.detection_head(detection_input)
        station_summary = self._pool(torch.cat((detection, detection_logits), dim=1),
                                     self.station_attention(detection), readout.detection_radar, len(radar))
        radar_input = torch.cat((radar, context[readout.radar_window], station_summary[:, :-1]), dim=1)
        radar_logits = self.radar_head(radar_input) + station_summary[:, -1:]
        return radar_logits.squeeze(1), detection_logits.squeeze(1)

    def predict_scan(self, graph, summaries):
        """One causal inference step, reusing spatial summaries from the preceding W-1 scans."""
        radar, detection = self.encode_spatial(graph)
        stations, rows = graph[OBSERVES].edge_index
        current = detection[rows]
        radar_rows = torch.arange(len(radar), device=radar.device)
        group_r = torch.zeros_like(radar_rows)
        group_d = torch.zeros_like(rows)
        scan = torch.cat((self._pool(radar, self.radar_pool(radar), group_r, 1),
                          self._pool(current, self.detection_pool(current), group_d, 1)), dim=1)
        summaries = [*summaries, scan][-self.window_size:]
        padded = [summaries[0]] * (self.window_size - len(summaries)) + summaries
        context, _ = self.gru(torch.stack(padded, dim=1))
        readout = ScanReadout(radar_rows, group_r, rows, group_d, stations)
        r, d = self._trust(radar, detection, context[:, -1], readout)
        return (self.attack_head(context[:, -1]), r, d), summaries

    def forward(self, window: WindowBatch | list[HeteroData]) -> STGATOutput:
        if isinstance(window, (list, tuple)):
            if len(window) != self.window_size:
                raise ValueError(f"Expected {self.window_size} consecutive scans")
            window = pack_windows([window]).to(self.radar_scales.device)
        if window.window_rows.size(1) != self.window_size:
            raise ValueError(f"Expected {self.window_size} consecutive scans")

        graphs: Batch = window.graphs
        radar, detection = self.encode_spatial(graphs)
        current = graphs["detection"].is_current
        radar_summary = self._pool(radar, self.radar_pool(radar), graphs["radar"].batch, graphs.num_graphs)
        detection_summary = self._pool(detection[current], self.detection_pool(detection[current]),
                                       graphs["detection"].batch[current], graphs.num_graphs)
        scans = torch.cat((radar_summary, detection_summary), dim=1)
        context, _ = self.gru(scans[window.window_rows])
        previous_radar, previous_detection = self._trust(radar, detection, context[:, -2], window.previous)
        current_radar, current_detection = self._trust(radar, detection, context[:, -1], window.current)
        return STGATOutput(self.attack_head(context[:, -1]), current_radar, current_detection,
                           previous_radar, previous_detection)
