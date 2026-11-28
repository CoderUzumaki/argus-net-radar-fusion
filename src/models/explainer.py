"""Read normalized GATv2 coefficients in the scan graph's edge order."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch_geometric.data import HeteroData

from src.graph.graph_builder import EDGE_DIMS
from src.models.st_gat import STGAT


@dataclass(frozen=True)
class EdgeAttention:
    edge_index: Tensor
    coefficients: Tensor  # [number of edges, number of heads]


@torch.no_grad()
def extract_attention(model: STGAT, graph: HeteroData) -> list[dict[tuple[str, str, str], EdgeAttention]]:
    """Return per-layer, per-relation edges and coefficients as CPU tensors."""
    graph = graph.clone().to(model.radar_scales.device)
    outputs = [{} for _ in model.spatial_layers]
    handles = []
    was_training = model.training
    model.eval()

    def capture(relation, output):
        def hook(_module, _inputs, coefficients):
            output[relation] = EdgeAttention(graph[relation].edge_index.cpu(), coefficients.detach().cpu())
        return hook

    try:
        for layer, output in zip(model.spatial_layers, outputs, strict=True):
            for relation in EDGE_DIMS:
                handles.append(layer.convs[relation].register_edge_update_forward_hook(capture(relation, output)))
        model.encode_spatial(graph)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    return outputs
