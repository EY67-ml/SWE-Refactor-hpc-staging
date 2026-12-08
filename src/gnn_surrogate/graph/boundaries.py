# gnn_surrogate/src/gnn_surrogate/graph/boundaries.py


"""Convert Tyneside raster boundary sections to a simulation-grid mask."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from collections.abc import Sequence

FloatArray = NDArray[np.float64]

# Direction codes from tyneside.yaml
TOP = 0
RIGHT = 1
BOTTOM = 2
LEFT = 3


def build_boundary_mask(
    nx: int,
    ny: int,
    boundary_sections: Sequence[tuple[int, int, int]],
    *,
    raster_width: int = 500,
    raster_height: int = 500,
) -> FloatArray:
    """Return a binary (ny, nx) mask of configured boundary cells.

    Each section is (start, stop, direction), with a half-open
    interval [start, stop) in the original raster index space.

    Raster rows are north-up; solver rows are south-up.
    """
    if nx < 1 or ny < 1:
        raise ValueError("nx and ny must be positive.")
    if raster_width < 1 or raster_height < 1:
        raise ValueError("Reference raster dimensions must be positive.")

    mask = np.zeros((ny, nx), dtype=np.float64)

    for section in boundary_sections:
        if len(section) != 3:
            raise ValueError(
                f"Expected (start, stop, direction), got {section!r}"
            )

        start, stop, direction = map(int, section)

        if direction not in (TOP, RIGHT, BOTTOM, LEFT):
            raise ValueError(f"Invalid boundary direction: {direction}")
        if not 0 <= start < stop:
            raise ValueError(f"Invalid boundary interval: {section!r}")

        if direction in (TOP, BOTTOM):
            if stop > raster_width:
                raise ValueError(f"Column interval exceeds raster: {section}")

            i0 = round(start * nx / raster_width)
            i1 = round(stop * nx / raster_width)
            i0 = max(0, min(nx, i0))
            i1 = max(0, min(nx, i1))

            row = ny - 1 if direction == TOP else 0
            mask[row, i0:i1] = 1.0

        else:
            if stop > raster_height:
                raise ValueError(f"Row interval exceeds raster: {section}")

            j0 = ny - round(stop * ny / raster_height)
            j1 = ny - round(start * ny / raster_height)
            j0 = max(0, min(ny, j0))
            j1 = max(0, min(ny, j1))

            col = nx - 1 if direction == RIGHT else 0
            mask[j0:j1, col] = 1.0

    return mask
