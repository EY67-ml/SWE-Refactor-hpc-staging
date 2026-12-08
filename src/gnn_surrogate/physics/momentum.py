# gnn_surrogate/src/gnn_surrogate/physics/momentum.py


"""Approximate shallow-water momentum-equation physics loss."""

from __future__ import annotations

import numpy as np
import torch

from gnn_surrogate.graph.features import GraphSample

# from coastal_swe.constants import GRAVITY, DRY_TOLERANCE

GRAVITY, DRY_TOLERANCE = 9.81, 1e-8


def _momentum_flux_x(
    state: torch.Tensor,
) -> torch.Tensor:
    """Return Rusanov momentum fluxes at vertical cell faces.

    Args:
        state: Physical conserved variables, shape (3, ny, nx):
            h, hu, hv.

    Returns:
        Momentum fluxes, shape (2, ny, nx - 1).
    """
    left = state[:, :, :-1]
    right = state[:, :, 1:]

    h_l = left[0].clamp_min(DRY_TOLERANCE)
    h_r = right[0].clamp_min(DRY_TOLERANCE)

    u_l = left[1] / h_l
    v_l = left[2] / h_l
    u_r = right[1] / h_r
    v_r = right[2] / h_r

    flux_l = torch.stack(
        (
            left[1] * u_l + 0.5 * GRAVITY * h_l.square(),
            left[1] * v_l,
        ),
        dim=0,
    )
    flux_r = torch.stack(
        (
            right[1] * u_r + 0.5 * GRAVITY * h_r.square(),
            right[1] * v_r,
        ),
        dim=0,
    )

    speed_l = u_l.abs() + torch.sqrt(GRAVITY * h_l)
    speed_r = u_r.abs() + torch.sqrt(GRAVITY * h_r)
    alpha = torch.maximum(speed_l, speed_r)

    jump = torch.stack(
        (right[1] - left[1], right[2] - left[2]),
        dim=0,
    )

    return 0.5 * (flux_l + flux_r) - 0.5 * alpha.unsqueeze(0) * jump


def _momentum_flux_y(
    state: torch.Tensor,
) -> torch.Tensor:
    """Return Rusanov momentum fluxes at horizontal cell faces.

    Returns shape (2, ny - 1, nx), for hu and hv fluxes.
    """
    lower = state[:, :-1, :]
    upper = state[:, 1:, :]

    h_l = lower[0].clamp_min(DRY_TOLERANCE)
    h_u = upper[0].clamp_min(DRY_TOLERANCE)

    u_l = lower[1] / h_l
    v_l = lower[2] / h_l
    u_u = upper[1] / h_u
    v_u = upper[2] / h_u

    flux_l = torch.stack(
        (
            lower[2] * u_l,
            lower[2] * v_l + 0.5 * GRAVITY * h_l.square(),
        ),
        dim=0,
    )
    flux_u = torch.stack(
        (
            upper[2] * u_u,
            upper[2] * v_u + 0.5 * GRAVITY * h_u.square(),
        ),
        dim=0,
    )

    speed_l = v_l.abs() + torch.sqrt(GRAVITY * h_l)
    speed_u = v_u.abs() + torch.sqrt(GRAVITY * h_u)
    alpha = torch.maximum(speed_l, speed_u)

    jump = torch.stack(
        (upper[1] - lower[1], upper[2] - lower[2]),
        dim=0,
    )

    return 0.5 * (flux_l + flux_u) - 0.5 * alpha.unsqueeze(0) * jump


def calculate_momentum_loss(
    prediction: torch.Tensor,
    sample: GraphSample,
    *,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    node_mean: np.ndarray,
    node_scale: np.ndarray,
    residual_scale: float = 1.0,
    current_state_normalised: torch.Tensor | None = None,
) -> torch.Tensor:
    """Calculate an approximate 2D SWE momentum residual loss.

    The residual uses the average of the current and predicted states
    over the saved snapshot interval. Bed slope is included; friction,
    rainfall-related momentum effects, and boundary-face residuals are
    not included in this initial implementation.
    """
    if nx < 3 or ny < 3:
        raise ValueError("Momentum loss requires nx and ny >= 3.")
    if dx <= 0.0 or dy <= 0.0:
        raise ValueError("dx and dy must be positive.")
    if residual_scale <= 0.0:
        raise ValueError("residual_scale must be positive.")
    if sample.next_time is None:
        raise ValueError("Momentum loss requires sample.next_time.")
    if sample.bathymetry is None:
        raise ValueError("Momentum loss requires sample.bathymetry.")

    dt = float(sample.next_time - sample.time)
    if dt <= 0.0:
        raise ValueError("The snapshot time interval must be positive.")

    expected_nodes = nx * ny
    if prediction.shape != (expected_nodes, 3):
        raise ValueError(
            f"Expected prediction shape {(expected_nodes, 3)}, "
            f"received {tuple(prediction.shape)}."
        )
    if sample.node_features.shape[0] != expected_nodes:
        raise ValueError("Node count does not match nx * ny.")

    mean = torch.as_tensor(
        node_mean[:3], dtype=prediction.dtype, device=prediction.device
    ).view(3, 1, 1)
    scale = torch.as_tensor(
        node_scale[:3], dtype=prediction.dtype, device=prediction.device
    ).view(3, 1, 1)

    if current_state_normalised is None:
        current_normalised = torch.as_tensor(
            sample.node_features[:, :3],
            dtype=prediction.dtype,
            device=prediction.device,
        )
    else:
        if current_state_normalised.shape != (nx * ny, 3):
            raise ValueError(
                "current_state_normalised must have shape "
                f"{(nx * ny, 3)}, received "
                f"{tuple(current_state_normalised.shape)}."
            )

        current_normalised = current_state_normalised.to(
            dtype=prediction.dtype,
            device=prediction.device,
        )

    current = (
        current_normalised.T.reshape(3, ny, nx) * scale + mean
    )

    predicted = (
        prediction.T.reshape(3, ny, nx) * scale + mean
    )

    # Midpoint state approximates the state over the saved time interval.
    state = 0.5 * (current + predicted)
    h = state[0].clamp_min(DRY_TOLERANCE)

    flux_x = _momentum_flux_x(state)
    flux_y = _momentum_flux_y(state)

    # Flux divergence at interior cell centres.
    div_x = (flux_x[:, 1:-1, 1:] - flux_x[:, 1:-1, :-1]) / dx
    div_y = (flux_y[:, 1:, 1:-1] - flux_y[:, :-1, 1:-1]) / dy

    momentum_dt = (predicted[1:3, 1:-1, 1:-1] -
                   current[1:3, 1:-1, 1:-1]) / dt

    bed = torch.as_tensor(
        sample.bathymetry,
        dtype=prediction.dtype,
        device=prediction.device,
    ).reshape(ny, nx)

    dz_dx = (bed[1:-1, 2:] - bed[1:-1, :-2]) / (2.0 * dx)
    dz_dy = (bed[2:, 1:-1] - bed[:-2, 1:-1]) / (2.0 * dy)

    bed_source = torch.stack(
        (
            GRAVITY * h[1:-1, 1:-1] * dz_dx,
            GRAVITY * h[1:-1, 1:-1] * dz_dy,
        ),
        dim=0,
    )

    residual = momentum_dt + div_x + div_y + bed_source

    # Ignore cells that are dry at both ends of the interval.
    wet = (
        (current[0, 1:-1, 1:-1] > DRY_TOLERANCE)
        | (predicted[0, 1:-1, 1:-1] > DRY_TOLERANCE)
    )

    if not torch.any(wet):
        return prediction.sum() * 0.0

    scaled_residual = residual / residual_scale
    return scaled_residual[:, wet].square().mean()
