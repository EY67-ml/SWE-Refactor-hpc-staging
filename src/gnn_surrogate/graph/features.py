# gnn_surrogate/src/gnn_surrogate/graph/features.py


"""Assemble graph features and next-snapshot targets from SWE data."""

from __future__ import annotations
from typing import Protocol
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gnn_surrogate.data.hdf5_reader import HDF5SWEReader
from gnn_surrogate.graph.builder import GraphBuilder, GraphTopology
from gnn_surrogate.graph.boundaries import build_boundary_mask


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass
class GraphSample:
    """Graph representation of one SWE simulation snapshot."""

    node_features: FloatArray
    edge_index: IntArray
    edge_features: FloatArray
    global_features: FloatArray
    target: FloatArray | None
    time: float
    next_time: float | None
    bathymetry: FloatArray | None = None
    boundary_mask: FloatArray | None = None
    target_global_features: FloatArray | None = None


class SWEReaderProtocol(Protocol):
    """Interface required by GraphFeatureEncoder."""

    @property
    def grid_shape(self) -> tuple[int, int]:
        ...

    @property
    def x(self) -> FloatArray:
        ...

    @property
    def y(self) -> FloatArray:
        ...

    @property
    def bathymetry(self) -> FloatArray:
        ...

    @property
    def n_snapshots(self) -> int:
        ...

    def read_snapshot(self, index: int) -> dict:
        ...
class GraphFeatureEncoder:
    """Assemble physical features on a structured SWE grid."""

    NODE_FEATURE_NAMES = (
        "h",
        "hu",
        "hv",
        "bathymetry",
        "x_normalised",
        "y_normalised",
        "boundary_mask",
    )

    GLOBAL_FEATURE_NAMES = (
        "coastal_water_level_m",
        "river_depth_m",
        "river_discharge_m3_s",
    )

    TARGET_FEATURE_NAMES = ("h", "hu", "hv")

    EDGE_FEATURE_NAMES = GraphBuilder.EDGE_FEATURE_NAMES

    def __init__(
        self,
        reader: SWEReaderProtocol,
        *,
        boundary_sections: tuple[tuple[int, int, int], ...]
            | list[tuple[int, int, int]],
        reference_raster_width: int = 500,
        reference_raster_height: int = 500,
    ) -> None:
        self.reader = reader

        ny, nx = reader.grid_shape
        self.ny = int(ny)
        self.nx = int(nx)
        self.n_nodes = self.nx * self.ny

        self.boundary_mask = build_boundary_mask(
            nx=self.nx,
            ny=self.ny,
            boundary_sections=boundary_sections,
            raster_width=reference_raster_width,
            raster_height=reference_raster_height,
        ).reshape(-1)

        bathymetry = np.asarray(
            reader.bathymetry,
            dtype=np.float64,
        )

        if bathymetry.shape != (self.ny, self.nx):
            raise ValueError(
                "Bathymetry shape does not match the reader grid: "
                f"{bathymetry.shape} != {(self.ny, self.nx)}."
            )

        self.bathymetry = bathymetry.reshape(-1).copy()

        self.topology: GraphTopology = GraphBuilder(
            reader.x,
            reader.y,
        ).topology

        if self.topology.n_nodes != self.n_nodes:
            raise ValueError(
                "Graph topology node count does not match the SWE grid."
            )
    
    def encode_snapshot(
        self,
        index: int,
        *,
        include_target: bool = True,
    ) -> GraphSample:
        """Build features for one snapshot and optionally its next target.

        The target is the next saved snapshot, not necessarily the next
        numerical solver timestep.
        """
        if not 0 <= index < self.reader.n_snapshots:
            raise IndexError(
                f"Snapshot index {index} is outside "
                f"0..{self.reader.n_snapshots - 1}."
            )

        if include_target and index + 1 >= self.reader.n_snapshots:
            raise IndexError(
                "The final snapshot has no subsequent training target. "
                "Use include_target=False for inference."
            )

        snapshot = self.reader.read_snapshot(index)

        fields = []
        for name in self.TARGET_FEATURE_NAMES:
            field = np.asarray(snapshot[name], dtype=np.float64)

            if field.shape != (self.ny, self.nx):
                raise ValueError(
                    f"Snapshot field {name!r} has shape {field.shape}; "
                    f"expected {(self.ny, self.nx)}."
                )

            fields.append(field.reshape(-1))

        node_features = np.column_stack(
            (
                *fields,
                self.bathymetry,
                self.topology.x_normalised,
                self.topology.y_normalised,
                self.boundary_mask
            )
        ).astype(np.float64, copy=False)

        forcing = snapshot["forcing"]
        missing_forcing = [
            name
            for name in self.GLOBAL_FEATURE_NAMES
            if name not in forcing
        ]

        if missing_forcing:
            raise ValueError(
                f"Snapshot {index} is missing forcing values: "
                f"{missing_forcing}"
            )

        global_features = np.asarray(
            [
                forcing[name]
                for name in self.GLOBAL_FEATURE_NAMES
            ],
            dtype=np.float64,
        )

        target: FloatArray | None = None
        next_time: float | None = None
        target_global_features: FloatArray | None = None

        if include_target:
            next_snapshot = self.reader.read_snapshot(index + 1)

            # Retain the forcing at the target timestamp in physical units.
            next_forcing = next_snapshot["forcing"]

            missing_target_forcing = [
                name
                for name in self.GLOBAL_FEATURE_NAMES
                if name not in next_forcing
            ]

            if missing_target_forcing:
                raise ValueError(
                    f"Snapshot {index + 1} is missing target forcing values: "
                    f"{missing_target_forcing}"
                )

            target_global_features = np.asarray(
                [
                    next_forcing[name]
                    for name in self.GLOBAL_FEATURE_NAMES
                ],
                dtype=np.float64,
            )

            target_fields = []

            for name in self.TARGET_FEATURE_NAMES:
                field = np.asarray(
                    next_snapshot[name],
                    dtype=np.float64,
                )

                if field.shape != (self.ny, self.nx):
                    raise ValueError(
                        f"Target field {name!r} has shape {field.shape}; "
                        f"expected {(self.ny, self.nx)}."
                    )

                target_fields.append(field.reshape(-1))

            target = np.column_stack(target_fields).astype(
                np.float64,
                copy=False,
            )

            next_time = float(next_snapshot["time"])

        return GraphSample(
            node_features=node_features,
            edge_index=self.topology.edge_index,
            edge_features=self.topology.edge_features,
            global_features=global_features,
            target=target,
            time=float(snapshot["time"]),
            next_time=next_time,
            bathymetry=self.bathymetry.copy(),
            boundary_mask=self.boundary_mask.copy(),
            target_global_features=target_global_features,
        )
