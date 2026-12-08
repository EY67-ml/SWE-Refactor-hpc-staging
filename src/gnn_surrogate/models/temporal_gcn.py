# gnn_surrogate/src/gnn_surrogate/models/temporal_gcn.py

''' T-GCN inpsired model for temporal SWE state prediction
'''

from __future__ import annotations

import torch
from torch import Tensor, nn

class GraphConvolution(nn.Module):
    '''
    Apply degree-normalised graph aggregation followed by a linear map.
    '''
    def __init__(
            self,
            in_channels: int,
            out_channels: int,
    ) -> None:
        
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels)

    def forward(
            self,
            x: Tensor,
            edge_index: Tensor,
    ) -> Tensor:
        
        n_nodes = x.shape[0]
        source, destination = edge_index

        nodes = torch.arange(n_nodes, device=x.device)
        source = torch.cat([source, nodes])
        destination = torch.cat([destination, nodes])

        degree = torch.zeros(
            n_nodes,
            dtype=x.dtype,
            device=x.device,
        )

        degree.index_add_(
            0,
            destination,
            torch.ones_like(destination, dtype=x.dtype)
        )

        inv_sqrt_degree = degree.clamp_min(1).rsqrt()

        weights = (
            inv_sqrt_degree[source]
            * inv_sqrt_degree[destination]
        )

        aggregated = torch.zeros_like(x)

        aggregated.index_add_(
            0,
            destination,
            x[source] * weights.unsqueeze(-1),
        )

        return self.linear(aggregated)



class TGCNCell(nn.Module):
    '''
    GRU-style temporal update with graph convolution in its gates.
    '''

    def __init__(
            self,
            input_channels: int,
            hidden_channels: int,
    ) -> None:

        super().__init__()

        combined_channels = input_channels + hidden_channels

        self.gates = GraphConvolution(
            combined_channels,
            2 * hidden_channels,
        )
        self.candidate = GraphConvolution(
            combined_channels,
            hidden_channels,
        )

        self.hidden_channels = hidden_channels

    def forward(
            self,
            x: Tensor,
            hidden: Tensor,
            edge_index: Tensor,
    ) -> Tensor:

        gate_values = torch.sigmoid(
            self.gates(
                torch.cat([x, hidden], dim=-1),
                edge_index,
            )
        )

        update_gate, reset_gate = gate_values.chunk(2, dim=-1)

        candidate = torch.tanh(
            self.candidate(
                torch.cat([x, reset_gate * hidden], dim=-1),
                edge_index
            )
        )

        return (
            (1.0 - update_gate) * hidden
            + update_gate * candidate
        )
    
class TemporalGCN(nn.Module):
    '''
    Predict next SWE state from a sequence of graph samples
    '''
#
    def __init__(
            self,
            node_channels: int = 7,
            global_channels: int = 3,
            hidden_channels: int = 64,
            out_channels: int = 3
    ) -> None:
        super().__init__()

        # Append global forcing at each timestep
        self.cell = TGCNCell(
            input_channels=node_channels + global_channels,
            hidden_channels=hidden_channels,
        )

        self.readout = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, out_channels),
        )

        self.hidden_channels = hidden_channels

    def forward(
            self,
            node_sequence: Tensor,
            edge_index: Tensor,
            global_sequence: Tensor,
            hidden: Tensor | None = None,
    ) -> Tensor:
        
        """
        node_sequence:   (sequence_length, n_nodes, node_channels)
        edge_index:      (2, n_edges)
        global_sequence: (sequence_length, global_channels)
        hidden:          optional (n_nodes, hidden_channels)

        Returns:
            (n_nodes, out_channels), normally next h, hu and hv.
        """

        if node_sequence.ndim != 3:
            raise ValueError(
                "node_sequence must have shape (T, N, F)"
            )

        sequence_length, n_nodes, _ = node_sequence.shape

        if sequence_length < 1:
            raise ValueError("At least one input snapshot required.")

        if global_sequence.ndim != 2:
            raise ValueError(
                "global_sequence must have shape (T, G), "
                f"got {tuple(global_sequence.shape)}"
            )

        if global_sequence.shape[0] != sequence_length:
            raise ValueError(
                "Node and global sequences must have the same lengths: "
                f"node sequence={sequence_length}, "
                f"global sequence={global_sequence.shape[0]}"
            )

        if hidden is None:
            hidden = node_sequence.new_zeros(
                n_nodes,
                self.hidden_channels,
            )

        for t in range(sequence_length):
            forcing = global_sequence[t].unsqueeze(0).expand(n_nodes, -1)

            x = torch.cat(
                [node_sequence[t], forcing],
                dim=-1,
            )

            hidden = self.cell(
                x,
                hidden,
                edge_index
            )

        return self.readout(hidden)