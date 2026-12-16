"""Native relation-aware message passing over concept and event graphs."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class SemanticGraphOutput:
    node_embeddings: Tensor
    node_mask: Tensor


class NativeSemanticGraphEncoder(nn.Module):
    """Learn relational structure from node features and typed directed edges.

    Inputs are already-native feature vectors; no external embedding model is
    required. Invalid/padded edges are ignored, and graph structure remains
    explicit rather than being flattened into a bag of labels.
    """

    def __init__(self, *, width: int, num_relations: int = 64, depth: int = 2) -> None:
        super().__init__()
        if type(width) is not int or width < 1:
            raise ValueError("width must be a positive integer")
        if type(num_relations) is not int or num_relations < 1:
            raise ValueError("num_relations must be a positive integer")
        if type(depth) is not int or depth < 1:
            raise ValueError("depth must be a positive integer")
        self.width = width
        self.num_relations = num_relations
        self.relation_embedding = nn.Embedding(num_relations, width)
        self.message_layers = nn.ModuleList(
            nn.Sequential(nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, width))
            for _ in range(depth)
        )
        self.updates = nn.ModuleList(nn.GRUCell(width, width) for _ in range(depth))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(depth))
        # Shared directed-edge classifier used by the semantic learning objective.
        self.relation_predictor = nn.Sequential(
            nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, num_relations),
        )
        # Predict the next event representation from the current event and edge type.
        self.event_transition_predictor = nn.Sequential(
            nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, width),
        )

    def forward(
        self, node_features: Tensor, edge_index: Tensor, relation_ids: Tensor,
        node_mask: Tensor | None = None, edge_mask: Tensor | None = None,
    ) -> SemanticGraphOutput:
        if node_features.ndim != 3 or node_features.shape[-1] != self.width:
            raise ValueError("node_features must have shape [batch, nodes, width]")
        batch, nodes, _ = node_features.shape
        if nodes < 1 or not bool(torch.isfinite(node_features).all()):
            raise ValueError("node_features must contain finite non-empty node sets")
        if edge_index.ndim != 3 or edge_index.shape[0] != batch or edge_index.shape[-1] != 2:
            raise ValueError("edge_index must have shape [batch, edges, 2]")
        if edge_index.dtype not in (torch.int32, torch.int64):
            raise ValueError("edge_index must use an integer dtype")
        if relation_ids.shape != edge_index.shape[:2] or relation_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("relation_ids must be an integer tensor matching [batch, edges]")
        if edge_index.device != node_features.device or relation_ids.device != node_features.device:
            raise ValueError("graph tensors must share a device")
        valid_nodes = (
            torch.ones((batch, nodes), dtype=torch.bool, device=node_features.device)
            if node_mask is None else node_mask.to(device=node_features.device, dtype=torch.bool)
        )
        if valid_nodes.shape != (batch, nodes) or not bool(valid_nodes.any(dim=1).all()):
            raise ValueError("node_mask must leave at least one valid node per graph")
        valid_edges = (
            torch.ones(edge_index.shape[:2], dtype=torch.bool, device=node_features.device)
            if edge_mask is None else edge_mask.to(device=node_features.device, dtype=torch.bool)
        )
        if valid_edges.shape != edge_index.shape[:2]:
            raise ValueError("edge_mask must match [batch, edges]")
        states = node_features * valid_nodes.unsqueeze(-1).to(node_features.dtype)
        for batch_index in range(batch):
            selected = valid_edges[batch_index]
            edges = edge_index[batch_index, selected].long()
            relations = relation_ids[batch_index, selected].long()
            if edges.numel() == 0:
                continue
            if bool(((edges < 0) | (edges >= nodes)).any()):
                raise ValueError("edge_index references a node outside the graph")
            if bool(((relations < 0) | (relations >= self.num_relations)).any()):
                raise ValueError("relation_ids contains an unknown relation type")
            if not bool(valid_nodes[batch_index, edges].all()):
                raise ValueError("valid edges cannot reference padded nodes")
        for message_layer, update, norm in zip(self.message_layers, self.updates, self.norms):
            next_states = states.clone()
            for batch_index in range(batch):
                selected = valid_edges[batch_index]
                edges = edge_index[batch_index, selected].long()
                if edges.numel() == 0:
                    continue
                source, target = edges[:, 0], edges[:, 1]
                relation = self.relation_embedding(relation_ids[batch_index, selected].long())
                messages = message_layer(torch.cat((states[batch_index, source], relation), dim=-1))
                aggregate = states.new_zeros((nodes, self.width))
                degree = states.new_zeros((nodes, 1))
                aggregate.index_add_(0, target, messages)
                degree.index_add_(0, target, states.new_ones((target.shape[0], 1)))
                aggregate = aggregate / degree.clamp_min(1.0)
                updated = update(aggregate, states[batch_index])
                next_states[batch_index] = norm(states[batch_index] + updated)
            states = next_states * valid_nodes.unsqueeze(-1).to(states.dtype)
        return SemanticGraphOutput(states, valid_nodes)
