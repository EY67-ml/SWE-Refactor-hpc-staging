# gnn_surrogate/src/gnn_surrogate/physics/boundary_depth.py

"""Physics-informed boundary conditions for the SWE GNN."""

from __future__ import annotations

import torch

from gnn_surrogate.graph.features import GraphSample


def calculate_boundary_depth_loss(
    prediction: torch.Tensor,
    sample: GraphSample,
    *,
    depth_mean: float,
    depth_scale: float,
) -> torch.Tensor:
    """Calculate the prescribed water-level boundary loss.

    The prescribed water level is read from the target snapshot's forcing.
    The physical target depth is max(0, water level - bed elevation).

    Args:
        prediction:
            Normalised GNN predictions with shape (N, 3), containing
            h, hu and hv.
        sample:
            Graph sample containing raw bathymetry, the boundary mask,
            and target-snapshot forcing in physical units.
        depth_mean:
            Training-set mean used to normalise water depth.
        depth_scale:
            Training-set scale used to normalise water depth.

    Returns:
        Scalar mean squared error over boundary nodes, in normalised
        depth units.

    Note:
        This constrains depth only. Momentum and river discharge are not
        directly constrained by this loss.
    """
    if sample.bathymetry is None:
        raise ValueError(
            "Boundary loss requires raw bathymetry in GraphSample."
        )

    if sample.boundary_mask is None:
        raise ValueError(
            "Boundary loss requires a boundary mask in GraphSample."
        )

    if sample.target_global_features is None:
        raise ValueError(
            "Boundary loss requires target-snapshot forcing values."
        )

    if prediction.ndim != 2 or prediction.shape[1] != 3:
        raise ValueError(
            "Prediction must have shape (N, 3) for h, hu and hv."
        )

    if depth_scale <= 0:
        raise ValueError("depth_scale must be positive.")

    bathymetry = torch.as_tensor(
        sample.bathymetry,
        dtype=prediction.dtype,
        device=prediction.device,
    )

    boundary_mask = torch.as_tensor(
        sample.boundary_mask,
        dtype=torch.bool,
        device=prediction.device,
    )

    target_forcing = torch.as_tensor(
        sample.target_global_features,
        dtype=prediction.dtype,
        device=prediction.device,
    )

    if bathymetry.shape != (prediction.shape[0],):
        raise ValueError(
            "Bathymetry must contain one value per graph node."
        )

    if boundary_mask.shape != (prediction.shape[0],):
        raise ValueError(
            "Boundary mask must contain one value per graph node."
        )

    if target_forcing.ndim != 1 or target_forcing.numel() < 1:
        raise ValueError(
            "Target forcing must contain the prescribed coastal water level."
        )

    if not torch.any(boundary_mask):
        raise ValueError(
            "Boundary loss cannot be calculated: no boundary nodes marked."
        )

    # Global feature 0 is coastal_water_level_m, in physical metres.
    prescribed_water_level = target_forcing[0]

    # Convert the prescribed water-surface elevation to depth above the bed.
    target_depth = torch.clamp(
        prescribed_water_level - bathymetry,
        min=0.0,
    )

    # Match the normalised depth channel produced by the GNN.
    target_depth_normalised = (
        target_depth - depth_mean
    ) / depth_scale

    predicted_depth_normalised = prediction[:, 0]

    return torch.mean(
        (
            predicted_depth_normalised[boundary_mask]
            - target_depth_normalised[boundary_mask]
        ) ** 2
    )