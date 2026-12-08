# gnn_surrogate/src/gnn_surrogate/physics/continuity.py


"""Continuity-equation loss for the structured-grid SWE GNN."""

from __future__ import annotations

import torch

# from swe.src.coastal_swe.constants import GRAVITY, DRY_TOLERANCE

GRAVITY = 9.81
DRY_TOLERANCE = 1e-8

def _mass_flux_x(
    state: torch.Tensor,
    bathymetry: torch.Tensor,
) -> torch.Tensor:
    """Well-balanced Rusanov mass flux across x-faces."""
    left = state[:, :, :-1]
    right = state[:, :, 1:]

    h_l = left[0].clamp_min(0.0)
    h_r = right[0].clamp_min(0.0)
    q_l = left[1]
    q_r = right[1]

    z_l = bathymetry[:, :-1]
    z_r = bathymetry[:, 1:]
    z_face = torch.maximum(z_l, z_r)

    # Hydrostatic reconstruction at the shared face.
    h_l_star = (h_l + z_l - z_face).clamp_min(0.0)
    h_r_star = (h_r + z_r - z_face).clamp_min(0.0)

    u_l = torch.where(
        h_l > DRY_TOLERANCE,
        q_l / h_l.clamp_min(DRY_TOLERANCE),
        torch.zeros_like(q_l),
    )
    u_r = torch.where(
        h_r > DRY_TOLERANCE,
        q_r / h_r.clamp_min(DRY_TOLERANCE),
        torch.zeros_like(q_r),
    )

    q_l_star = h_l_star * u_l
    q_r_star = h_r_star * u_r

    wave_speed = torch.maximum(
        u_l.abs() + torch.sqrt(GRAVITY * h_l_star),
        u_r.abs() + torch.sqrt(GRAVITY * h_r_star),
    )

    return (
        0.5 * (q_l_star + q_r_star)
        - 0.5 * wave_speed * (h_r_star - h_l_star)
    )


def _mass_flux_y(
    state: torch.Tensor,
    bathymetry: torch.Tensor,
) -> torch.Tensor:
    """Well-balanced Rusanov mass flux across y-faces."""
    bottom = state[:, :-1, :]
    top = state[:, 1:, :]

    h_b = bottom[0].clamp_min(0.0)
    h_t = top[0].clamp_min(0.0)
    q_b = bottom[2]
    q_t = top[2]

    z_b = bathymetry[:-1, :]
    z_t = bathymetry[1:, :]
    z_face = torch.maximum(z_b, z_t)

    # Hydrostatic reconstruction at the shared face.
    h_b_star = (h_b + z_b - z_face).clamp_min(0.0)
    h_t_star = (h_t + z_t - z_face).clamp_min(0.0)

    v_b = torch.where(
        h_b > DRY_TOLERANCE,
        q_b / h_b.clamp_min(DRY_TOLERANCE),
        torch.zeros_like(q_b),
    )
    v_t = torch.where(
        h_t > DRY_TOLERANCE,
        q_t / h_t.clamp_min(DRY_TOLERANCE),
        torch.zeros_like(q_t),
    )

    q_b_star = h_b_star * v_b
    q_t_star = h_t_star * v_t

    wave_speed = torch.maximum(
        v_b.abs() + torch.sqrt(GRAVITY * h_b_star),
        v_t.abs() + torch.sqrt(GRAVITY * h_t_star),
    )

    return (
        0.5 * (q_b_star + q_t_star)
        - 0.5 * wave_speed * (h_t_star - h_b_star)
    )



def calculate_continuity_loss(
    prediction: torch.Tensor,
    sample,
    *,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    node_mean,
    node_scale,
    residual_scale: float = 0.01,
    current_state_normalised: torch.Tensor | None = None,
) -> torch.Tensor:
    """Penalise violations of depth-integrated mass continuity.

    prediction is the normalised next-state prediction, shape (N, 3).
    sample.node_features contains the normalised current state.
    node_mean and node_scale are the fitted node-feature statistics.

    Rainfall, infiltration and explicit defence fluxes are not included
    in this initial version.
    """
    if prediction.shape != (nx * ny, 3):
        raise ValueError(
            f"Expected prediction shape {(nx * ny, 3)}, "
            f"received {tuple(prediction.shape)}."
        )

    if sample.node_features.shape[0] != nx * ny:
        raise ValueError("Sample node count does not match grid dimensions.")

    if sample.next_time is None:
        raise ValueError("Continuity loss requires a next snapshot time.")

    dt = float(sample.next_time - sample.time)

    if dt <= 0.0:
        raise ValueError("Snapshot interval must be positive.")
    if dx <= 0.0 or dy <= 0.0:
        raise ValueError("Grid spacing must be positive.")
    if residual_scale <= 0.0:
        raise ValueError("residual_scale must be positive.")
    if nx < 3 or ny < 3:
        raise ValueError("Grid must be at least 3 by 3.")

    mean = torch.as_tensor(
        node_mean, dtype=prediction.dtype, device=prediction.device
    )[:3]
    scale = torch.as_tensor(
        node_scale, dtype=prediction.dtype, device=prediction.device
    )[:3]

    if mean.numel() != 3 or scale.numel() != 3:
        raise ValueError("Normalisation statistics must include h, hu and hv.")
    if torch.any(scale <= 0):
        raise ValueError("Normalisation scales must be positive.")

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
        current_normalised * scale + mean
    ).T.reshape(3, ny, nx)

    predicted = (
        prediction * scale + mean
    ).T.reshape(3, ny, nx)

    # Midpoint approximation over the interval between saved snapshots.
    midpoint = 0.5 * (current + predicted)

    bathymetry = torch.as_tensor(
        sample.bathymetry,
        dtype=prediction.dtype,
        device=prediction.device,
    ).reshape(ny, nx)

    flux_x = _mass_flux_x(midpoint, bathymetry)
    flux_y = _mass_flux_y(midpoint, bathymetry)

    dh_dt = (predicted[0] - current[0]) / dt

    divergence_x = (flux_x[:, 1:] - flux_x[:, :-1]) / dx
    divergence_y = (flux_y[1:, :] - flux_y[:-1, :]) / dy

    # Interior cells only: exclude the outermost row and column.
    residual = (
        dh_dt[1:-1, 1:-1]
        + divergence_x[1:-1, :]
        + divergence_y[:, 1:-1]
    )

    return torch.mean((residual / residual_scale).square())
