# gnn_surrogate/src/gnn_surrogate/graph/bilder.py


"""Build graph topology for a structured SWE grid."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class GraphTopology:
    """Static topology and geometric information for a grid graph."""

    edge_index: IntArray
    edge_features: FloatArray
    x_coordinates: FloatArray
    y_coordinates: FloatArray
    x_normalised: FloatArray
    y_normalised: FloatArray
    nx: int
    ny: int

    @property
    def n_nodes(self) -> int:
        return self.nx * self.ny


class GraphBuilder:
    """Build a directed four-neighbour graph from 1D grid coordinates."""

    EDGE_FEATURE_NAMES = (
        "delta_x_m",
        "delta_y_m",
        "distance_m",
    )

    def __init__(
        self,
        x: FloatArray,
        y: FloatArray,
    ) -> None:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        if x.ndim != 1 or y.ndim != 1:
            raise ValueError("Grid coordinates x and y must be 1D arrays.")

        if x.size == 0 or y.size == 0:
            raise ValueError("Grid coordinates cannot be empty.")

        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError("Grid coordinates must contain finite values.")

        self.nx = int(x.size)
        self.ny = int(y.size)

        xx, yy = np.meshgrid(x, y, indexing="xy")

        self.x_coordinates = xx.reshape(-1).copy()
        self.y_coordinates = yy.reshape(-1).copy()

        self.x_normalised = self._scale_coordinates(x)[
            np.tile(np.arange(self.nx), self.ny)
        ]
        self.y_normalised = self._scale_coordinates(y)[
            np.repeat(np.arange(self.ny), self.nx)
        ]

        self.topology = self._build_topology()

    @staticmethod
    def _scale_coordinates(coordinates: FloatArray) -> FloatArray:
        """Map coordinate values to [-1, 1] over the grid extent."""
        minimum = float(np.min(coordinates))
        maximum = float(np.max(coordinates))

        if maximum == minimum:
            return np.zeros_like(coordinates)

        return (
            2.0 * (coordinates - minimum) / (maximum - minimum) - 1.0
        )

    def _build_topology(self) -> GraphTopology:
        """Connect horizontal and vertical neighbours in both directions."""
        node_ids = np.arange(
            self.nx * self.ny,
            dtype=np.int64,
        ).reshape(self.ny, self.nx)

        # Each horizontal and vertical connection, initially one-way.
        horizontal_source = node_ids[:, :-1].reshape(-1)
        horizontal_target = node_ids[:, 1:].reshape(-1)

        vertical_source = node_ids[:-1, :].reshape(-1)
        vertical_target = node_ids[1:, :].reshape(-1)

        # Include both directions for message passing.
        source = np.concatenate(
            (
                horizontal_source,
                vertical_source,
                horizontal_target,
                vertical_target,
            )
        )

        destination = np.concatenate(
            (
                horizontal_target,
                vertical_target,
                horizontal_source,
                vertical_source,
            )
        )

        edge_index = np.stack((source, destination), axis=0)

        # Displacement is destination minus source.
        delta_x = (
            self.x_coordinates[destination]
            - self.x_coordinates[source]
        )
        delta_y = (
            self.y_coordinates[destination]
            - self.y_coordinates[source]
        )
        distance = np.hypot(delta_x, delta_y)

        edge_features = np.column_stack(
            (delta_x, delta_y, distance)
        ).astype(np.float64)

        return GraphTopology(
            edge_index=edge_index,
            edge_features=edge_features,
            x_coordinates=self.x_coordinates,
            y_coordinates=self.y_coordinates,
            x_normalised=self.x_normalised,
            y_normalised=self.y_normalised,
            nx=self.nx,
            ny=self.ny,
        )
