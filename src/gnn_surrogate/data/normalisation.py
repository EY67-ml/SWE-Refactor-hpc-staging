# gnn_surrogate/src/gnn_surrogate/data/normalisation.py


"""Fit and apply training-set feature normalisation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import NDArray

from gnn_surrogate.graph.features import GraphSample


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class FeatureStatistics:
    """Per-feature means and standard deviations."""

    mean: FloatArray
    scale: FloatArray


@dataclass
class _MomentAccumulator:
    """Accumulate feature moments without retaining all samples."""

    total: FloatArray
    total_squared: FloatArray
    count: int = 0

    @classmethod
    def create(cls, n_features: int) -> "_MomentAccumulator":
        return cls(
            total=np.zeros(n_features, dtype=np.float64),
            total_squared=np.zeros(n_features, dtype=np.float64),
        )

    def update(self, values: FloatArray) -> None:
        values = np.asarray(values, dtype=np.float64)

        if values.ndim != 2:
            raise ValueError(
                "Feature arrays must have shape (items, features)."
            )

        if values.shape[1] != self.total.size:
            raise ValueError("Inconsistent feature count.")

        if not np.all(np.isfinite(values)):
            raise ValueError(
                "Cannot fit normalisation on non-finite values."
            )

        self.total += np.sum(values, axis=0)
        self.total_squared += np.sum(values * values, axis=0)
        self.count += values.shape[0]

    def statistics(self, epsilon: float) -> FeatureStatistics:
        if self.count == 0:
            raise ValueError(
                "Cannot fit statistics without training data."
            )

        mean = self.total / self.count
        variance = np.maximum(
            self.total_squared / self.count - mean * mean,
            0.0,
        )
        standard_deviation = np.sqrt(variance)

        # Constant features are centred but not divided by zero.
        scale = np.where(
            standard_deviation > epsilon,
            standard_deviation,
            1.0,
        )

        return FeatureStatistics(mean=mean, scale=scale)


class GraphNormaliser:
    """Standardise graph features using training-set statistics.

    State variables h, hu and hv use the same statistics for node inputs
    and targets. Edge statistics are fitted from the first graph because
    the initial graph topology and geometry are static.
    """

    def __init__(self, *, epsilon: float = 1e-8) -> None:
        if epsilon <= 0:
            raise ValueError("epsilon must be positive.")

        self.epsilon = epsilon

        self.node_stats: FeatureStatistics | None = None
        self.global_stats: FeatureStatistics | None = None
        self.edge_stats: FeatureStatistics | None = None

        self._fitted = False

    def fit(
        self,
        samples: Iterable[GraphSample],
    ) -> "GraphNormaliser":
        """Fit statistics using training samples only."""
        node_accumulator: _MomentAccumulator | None = None
        global_accumulator: _MomentAccumulator | None = None
        edge_accumulator: _MomentAccumulator | None = None

        sample_count = 0

        for sample in samples:
            nodes = np.asarray(
                sample.node_features,
                dtype=np.float64,
            )
            globals_ = np.asarray(
                sample.global_features,
                dtype=np.float64,
            )
            edges = np.asarray(
                sample.edge_features,
                dtype=np.float64,
            )

            if nodes.ndim != 2:
                raise ValueError(
                    "node_features must have shape (N, F)."
                )
            if globals_.ndim != 1:
                raise ValueError(
                    "global_features must be a 1D array."
                )
            if edges.ndim != 2 or edges.shape[0] == 0:
                raise ValueError(
                    "edge_features must have shape (E, F), with E > 0."
                )

            
            if node_accumulator is None:
                node_accumulator = _MomentAccumulator.create(nodes.shape[1])
                global_accumulator = _MomentAccumulator.create(globals_.size)
                edge_accumulator = _MomentAccumulator.create(edges.shape[1])

                edge_accumulator.update(edges)

            # Explicitly narrow the optional types for Pylance.
            assert global_accumulator is not None
            assert edge_accumulator is not None

            if globals_.size != global_accumulator.total.size:
                raise ValueError("Inconsistent global feature count.")

            node_accumulator.update(nodes)
            global_accumulator.update(globals_.reshape(1, -1))

            sample_count += 1

        if sample_count == 0:
            raise ValueError("No training samples were supplied.")

        # These accumulators must exist after at least one sample.
        assert node_accumulator is not None
        assert global_accumulator is not None
        assert edge_accumulator is not None

        self.node_stats = node_accumulator.statistics(self.epsilon)
        self.global_stats = global_accumulator.statistics(self.epsilon)
        self.edge_stats = edge_accumulator.statistics(self.epsilon)

        self._fitted = True
        return self

    def transform(self, sample: GraphSample) -> GraphSample:
        """Return a normalised copy of a graph sample."""
        if (
            not self._fitted
            or self.node_stats is None
            or self.global_stats is None
            or self.edge_stats is None
        ):
            raise RuntimeError(
                "GraphNormaliser has not been fitted. Call fit() first."
            )

        nodes = np.asarray(
            sample.node_features,
            dtype=np.float64,
        )
        globals_ = np.asarray(
            sample.global_features,
            dtype=np.float64,
        )
        edges = np.asarray(
            sample.edge_features,
            dtype=np.float64,
        )

        if nodes.ndim != 2 or nodes.shape[1] != self.node_stats.mean.size:
            raise ValueError(
                "Node feature count does not match fitted statistics."
            )
        if globals_.shape != self.global_stats.mean.shape:
            raise ValueError(
                "Global feature shape does not match fitted statistics."
            )
        if edges.ndim != 2 or edges.shape[1] != self.edge_stats.mean.size:
            raise ValueError(
                "Edge feature count does not match fitted statistics."
            )

        target: FloatArray | None = None

        if sample.target is not None:
            raw_target = np.asarray(
                sample.target,
                dtype=np.float64,
            )

            if raw_target.ndim != 2 or raw_target.shape[1] != 3:
                raise ValueError("target must have shape (N, 3).")

            if self.node_stats.mean.size < 3:
                raise ValueError(
                    "Node statistics must include h, hu and hv."
                )

            target = (
                raw_target - self.node_stats.mean[:3]
            ) / self.node_stats.scale[:3]

        return GraphSample(
            node_features=(
                nodes - self.node_stats.mean
            ) / self.node_stats.scale,
            edge_index=sample.edge_index,
            edge_features=(
                edges - self.edge_stats.mean
            ) / self.edge_stats.scale,
            global_features=(
                globals_ - self.global_stats.mean
            ) / self.global_stats.scale,
            target=target,
            time=sample.time,
            next_time=sample.next_time,

            # Keep these in physical units; do not normalise them.
            bathymetry=sample.bathymetry,
            boundary_mask=sample.boundary_mask,
            target_global_features=sample.target_global_features,
        )

    def inverse_transform_target(
        self,
        target: FloatArray,
    ) -> FloatArray:
        """Convert predicted h, hu and hv back to physical units."""
        if not self._fitted or self.node_stats is None:
            raise RuntimeError(
                "GraphNormaliser has not been fitted."
            )

        target = np.asarray(target, dtype=np.float64)

        if target.shape[-1] != 3:
            raise ValueError(
                "Target's final dimension must contain h, hu and hv."
            )

        return (
            target * self.node_stats.scale[:3]
            + self.node_stats.mean[:3]
        )
