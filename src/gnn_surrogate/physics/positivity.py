# gnn_surrogate/src/gnn_surrogate/physics/positivity.py


"""Physical admissibility losses for SWE predictions."""

from __future__ import annotations

import torch


def calculate_non_negative_depth_loss(
    prediction: torch.Tensor,
    *,
    depth_mean: float,
    depth_scale: float,
) -> torch.Tensor:
    """Penalise negative physical water depths.

    Args:
        prediction:
            Normalised predictions with shape (N, 3), ordered as
            h, hu and hv.
        depth_mean:
            Training-set mean for the water-depth channel.
        depth_scale:
            Training-set scale for the water-depth channel.

    Returns:
        Mean squared negative-depth penalty, expressed in
        normalised depth units.
    """
    if prediction.ndim != 2 or prediction.shape[1] != 3:
        raise ValueError(
            "Prediction must have shape (N, 3) for h, hu and hv."
        )

    if prediction.shape[0] == 0:
        raise ValueError("Prediction must contain at least one node.")

    if depth_scale <= 0:
        raise ValueError("depth_scale must be positive.")

    # Convert the normalised depth prediction back to metres.
    depth_m = prediction[:, 0] * depth_scale + depth_mean

    # Penalise only depths below zero. Dividing by depth_scale
    # keeps the loss on a scale comparable to normalised depth MSE.
    negative_depth = torch.relu(-depth_m) / depth_scale

    return torch.mean(negative_depth.square())
