"""Physics-informed losses for the SWE GNN."""

from gnn_surrogate.physics.boundary_depth import (
    calculate_boundary_depth_loss,
)
from gnn_surrogate.physics.positivity import (
    calculate_non_negative_depth_loss,
)
from gnn_surrogate.physics.continuity import calculate_continuity_loss

from gnn_surrogate.physics.momentum import calculate_momentum_loss

__all__ = [
    "calculate_boundary_depth_loss",
    "calculate_non_negative_depth_loss",
    "calculate_continuity_loss",
    "calculate_momentum_loss",
]