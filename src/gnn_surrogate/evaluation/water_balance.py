# gnn_surrogate/src/gnn_surrogate/evaluation/water_balance.py

"""Water-volume diagnostics for SWE surrogate evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class WaterBalance:
    """Water-volume summary for a single model state."""

    volume_m3: float
    mean_depth_m: float
    max_depth_m: float
    wet_cells: int
    total_cells: int


def calculate_water_balance(
    depth_m: NDArray[np.floating],
    *,
    dx: float,
    dy: float,
    wet_threshold_m: float = 0.01,
    valid_mask: NDArray[np.bool_] | None = None,
) -> WaterBalance:
    """Calculate water volume and depth statistics.

    Args:
        depth_m: Physical water depths, shape (ny, nx), in metres.
        dx: Cell width in metres.
        dy: Cell height in metres.
        wet_threshold_m: Depth above which a cell is considered wet.
        valid_mask: Optional True-for-valid-cells mask.

    Notes:
        Volume is the sum of depth times cell area. This assumes
        the supplied depths are cell-average depths on a Cartesian grid.
    """
    depth = np.asarray(depth_m, dtype=np.float64)

    if depth.ndim != 2:
        raise ValueError("depth_m must have shape (ny, nx).")
    if dx <= 0.0 or dy <= 0.0:
        raise ValueError("dx and dy must be positive.")
    if wet_threshold_m < 0.0:
        raise ValueError("wet_threshold_m must be non-negative.")
    if not np.all(np.isfinite(depth)):
        raise ValueError("depth_m contains non-finite values.")

    if valid_mask is None:
        valid = np.ones(depth.shape, dtype=bool)
    else:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != depth.shape:
            raise ValueError("valid_mask shape must match depth_m.")

    if not np.any(valid):
        raise ValueError("No valid cells were supplied.")

    valid_depth = depth[valid]

    # Do not silently clip negative depths here: they are useful
    # evidence of a numerical or prediction problem.
    area = dx * dy
    volume = float(np.sum(valid_depth) * area)

    return WaterBalance(
        volume_m3=volume,
        mean_depth_m=float(np.mean(valid_depth)),
        max_depth_m=float(np.max(valid_depth)),
        wet_cells=int(np.count_nonzero(valid_depth > wet_threshold_m)),
        total_cells=int(valid_depth.size),
    )


def compare_water_volumes(
    reference_depth_m: NDArray[np.floating],
    predicted_depth_m: NDArray[np.floating],
    *,
    dx: float,
    dy: float,
    valid_mask: NDArray[np.bool_] | None = None,
) -> dict[str, float]:
    """Compare reference and predicted water volume at one timestamp."""
    reference = calculate_water_balance(
        reference_depth_m, dx=dx, dy=dy, valid_mask=valid_mask
    )
    predicted = calculate_water_balance(
        predicted_depth_m, dx=dx, dy=dy, valid_mask=valid_mask
    )

    difference = predicted.volume_m3 - reference.volume_m3

    if abs(reference.volume_m3) > 1.0e-12:
        relative_error = difference / reference.volume_m3
    else:
        relative_error = float("nan")

    return {
        "reference_volume_m3": reference.volume_m3,
        "predicted_volume_m3": predicted.volume_m3,
        "volume_error_m3": difference,
        "relative_volume_error": relative_error,
        "reference_mean_depth_m": reference.mean_depth_m,
        "predicted_mean_depth_m": predicted.mean_depth_m,
        "reference_max_depth_m": reference.max_depth_m,
        "predicted_max_depth_m": predicted.max_depth_m,
        "reference_wet_cells": float(reference.wet_cells),
        "predicted_wet_cells": float(predicted.wet_cells),
    }
