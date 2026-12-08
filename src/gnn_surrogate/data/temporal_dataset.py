# gnn_surrogate/src/gnn_surrogate/data/temporal_dataset.py


"""Chronological dataset access for SWE graph-surrogate training."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterator

import numpy as np

from gnn_surrogate.graph.features import (
    GraphFeatureEncoder,
    GraphSample,
)


@dataclass(frozen=True)
class TemporalSplit:
    """Indices of input-target pairs in chronological order."""

    train: range
    validation: range
    test: range

    @property
    def n_train(self) -> int:
        return len(self.train)

    @property
    def n_validation(self) -> int:
        return len(self.validation)

    @property
    def n_test(self) -> int:
        return len(self.test)


def chronological_split(
    n_snapshots: int,
    *,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> TemporalSplit:
    """Split consecutive-snapshot pairs without shuffling.

    Pair i uses snapshot i as input and snapshot i+1 as target.
    """
    if n_snapshots < 4:
        raise ValueError(
            "At least four snapshots are required for "
            "train, validation and test splits."
        )

    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1.")

    if not 0.0 < validation_fraction < 1.0:
        raise ValueError(
            "validation_fraction must be between 0 and 1."
        )

    if train_fraction + validation_fraction >= 1.0:
        raise ValueError(
            "Training and validation fractions must sum to less than 1."
        )

    n_pairs = n_snapshots - 1

    n_train = int(n_pairs * train_fraction)
    n_validation = int(n_pairs * validation_fraction)

    # Ensure that all three partitions contain at least one pair.
    n_train = max(1, n_train)
    n_validation = max(1, n_validation)

    if n_train + n_validation >= n_pairs:
        raise ValueError(
            "Not enough snapshot pairs for the requested split."
        )

    train_end = n_train
    validation_end = n_train + n_validation

    return TemporalSplit(
        train=range(0, train_end),
        validation=range(train_end, validation_end),
        test=range(validation_end, n_pairs),
    )


class TemporalGraphDataset:
    """Lazily encode input-target pairs from an SWE HDF5 run."""

    def __init__(
        self,
        encoder: GraphFeatureEncoder,
        indices: range,
    ) -> None:
        self.encoder = encoder
        self.indices = indices

        n_pairs = encoder.reader.n_snapshots - 1

        if any(index < 0 or index >= n_pairs for index in indices):
            raise IndexError(
                f"Pair indices must be between 0 and {n_pairs - 1}."
            )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> GraphSample:
        """Return one graph with its next-snapshot target."""
        if position < 0:
            position += len(self)

        if not 0 <= position < len(self):
            raise IndexError("Dataset position out of range.")

        snapshot_index = self.indices[position]

        return self.encoder.encode_snapshot(
            snapshot_index,
            include_target=True,
        )

    def __iter__(self) -> Iterator[GraphSample]:
        """Iterate over samples without caching the entire run."""
        for index in self.indices:
            yield self.encoder.encode_snapshot(
                index,
                include_target=True,
            )


def validate_timestamps(times: np.ndarray) -> dict[str, float]:
    """Validate timestamps and report the saved-output intervals."""
    times = np.asarray(times, dtype=np.float64)

    if times.ndim != 1 or times.size < 2:
        raise ValueError("At least two one-dimensional timestamps are required.")

    if not np.all(np.isfinite(times)):
        raise ValueError("Timestamps contain non-finite values.")

    intervals = np.diff(times)

    if np.any(intervals <= 0):
        raise ValueError(
            "Timestamps must be strictly increasing."
        )

    return {
        "minimum_interval_s": float(np.min(intervals)),
        "maximum_interval_s": float(np.max(intervals)),
        "mean_interval_s": float(np.mean(intervals)),
    }
