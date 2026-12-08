# gnn_surrogate/src/gnn_surrogate/models/message_passing.py


"""A message-passing GNN for one-step SWE prediction."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class MessagePassingLayer(nn.Module):
    """Exchange information between connected graph nodes."""

    def __init__(
        self,
        hidden_channels: int,
        edge_channels: int,
    ) -> None:
        super().__init__()

        self.message_network = nn.Sequential(
            nn.Linear(
                2 * hidden_channels + edge_channels,
                hidden_channels,
            ),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.SiLU(),
        )

        self.update_network = nn.Sequential(
            nn.Linear(2 * hidden_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels),
        )

        self.norm = nn.LayerNorm(hidden_channels)

    def forward(
        self,
        node_states: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
    ) -> Tensor:
        """Aggregate messages from source nodes into destination nodes."""

        n_nodes = node_states.shape[0]

        source = edge_index[0]
        destination = edge_index[1]

        source_states = node_states[source]
        destination_states = node_states[destination]

        messages = self.message_network(
            torch.cat(
                [source_states, destination_states, edge_features],
                dim=-1,
            )
        )

        aggregated = torch.zeros_like(node_states)
        aggregated.index_add_(0, destination, messages)

        degree = torch.zeros(
            (n_nodes, 1),
            dtype=node_states.dtype,
            device=node_states.device,
        )
        degree.index_add_(
            0,
            destination,
            torch.ones(
                (destination.numel(), 1),
                dtype=node_states.dtype,
                device=node_states.device,
            ),
        )

        aggregated = aggregated / degree.clamp_min(1.0)

        update = self.update_network(
            torch.cat([node_states, aggregated], dim=-1)
        )

        return self.norm(node_states + update)


class MessagePassingGNN(nn.Module):
    """Predict the next SWE state using graph state and global forcing.

    Inputs:
        node_features:   (n_nodes, node_channels)
        edge_index:      (2, n_edges)
        edge_features:   (n_edges, edge_channels)
        global_features: (global_channels,)

    Output:
        (n_nodes, out_channels), normally next h, hu and hv.
    """
#
    def __init__(
        self,
        node_channels: int = 7,
        edge_channels: int = 3,
        global_channels: int = 3,
        hidden_channels: int = 64,
        out_channels: int = 3,
        num_layers: int = 2,
    ) -> None:
        super().__init__()

        if num_layers < 1:
            raise ValueError("num_layers must be at least 1.")

        self.node_channels = node_channels
        self.edge_channels = edge_channels
        self.global_channels = global_channels
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels

        self.node_encoder = nn.Sequential(
            nn.Linear(node_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels),
        )

        self.global_encoder = nn.Sequential(
            nn.Linear(global_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels),
        )

        # Combine each node's representation with the encoded forcing.
        self.input_fusion = nn.Sequential(
            nn.Linear(2 * hidden_channels, hidden_channels),
            nn.SiLU(),
        )

        self.message_passing_layers = nn.ModuleList(
            [
                MessagePassingLayer(
                    hidden_channels=hidden_channels,
                    edge_channels=edge_channels,
                )
                for _ in range(num_layers)
            ]
        )

        self.prediction_head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, out_channels),
        )

        final_layer = self.prediction_head[-1]
        assert isinstance(final_layer, nn.Linear)

        nn.init.zeros_(final_layer.weight)
        nn.init.zeros_(final_layer.bias)

    def forward(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
        global_features: Tensor,
    ) -> Tensor:
        """Return one next-state prediction per node."""

        if node_features.ndim != 2:
            raise ValueError(
                "node_features must have shape (n_nodes, node_channels)."
            )

        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(
                "edge_index must have shape (2, n_edges)."
            )

        if edge_features.ndim != 2:
            raise ValueError(
                "edge_features must have shape (n_edges, edge_channels)."
            )

        if global_features.ndim != 1:
            raise ValueError(
                "global_features must have shape (global_channels,)."
            )

        if edge_index.shape[1] != edge_features.shape[0]:
            raise ValueError(
                "edge_index and edge_features have different edge counts."
            )

        if node_features.shape[1] != self.node_channels:
            raise ValueError("Unexpected number of node features.")

        if edge_features.shape[1] != self.edge_channels:
            raise ValueError("Unexpected number of edge features.")

        if global_features.shape[0] != self.global_channels:
            raise ValueError("Unexpected number of global features.")

        if not (
            node_features.device
            == edge_index.device
            == edge_features.device
            == global_features.device
        ):
            raise ValueError("All model inputs must be on the same device.")

        node_states = self.node_encoder(node_features)

        forcing_state = self.global_encoder(global_features)

        # Broadcast the same forcing representation to every grid node.
        forcing_per_node = forcing_state.unsqueeze(0).expand(
            node_states.shape[0], -1
        )

        node_states = self.input_fusion(
            torch.cat([node_states, forcing_per_node], dim=-1)
        )

        for layer in self.message_passing_layers:
            node_states = layer(
                node_states,
                edge_index,
                edge_features,
            )

        residual = self.prediction_head(node_states)
        current_state = node_features[:, :self.out_channels]

        return current_state + residual
