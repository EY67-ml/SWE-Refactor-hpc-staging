# gnn_surrogate/src/gnn_surrogate/graph/lazy_samples.py

from gnn_surrogate.graph.features import GraphSample, GraphFeatureEncoder
from gnn_surrogate.data.normalisation import GraphNormaliser
from gnn_surrogate.graph.temporal_samples import TemporalGraphSample

from collections.abc import Iterator, Sequence
import numpy as np

class LazyGraphSamples(Sequence[GraphSample]):
    """Encode and normalise samples on demand instead of caching full graphs."""

    def __init__(
        self,
        encoder: GraphFeatureEncoder,
        normaliser: GraphNormaliser,
        indices: np.ndarray,
    ) -> None:
        self.encoder = encoder
        self.normaliser = normaliser
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)
   
    def _get_sample(self, position: int) -> GraphSample:
        snapshot_index = int(self.indices[position])
        sample = self.encoder.encode_snapshot(
            snapshot_index,
            include_target=True,
        )
        return self.normaliser.transform(sample)

    def __getitem__(
        self,
        position: int | slice,
    ) -> GraphSample | list[GraphSample]:
        if isinstance(position, slice):
            return [
                self._get_sample(i)
                for i in range(*position.indices(len(self)))
            ]

        if position < 0:
            position += len(self.indices)

        if position < 0 or position >= len(self.indices):
            raise IndexError(position)

        return self._get_sample(position)


class LazyMultiRunGraphSamples(Sequence[GraphSample]):
    """Lazily encode samples drawn from multiple SWE trajectories."""

    def __init__(
        self,
        encoders: dict[str, GraphFeatureEncoder],
        references: list[tuple[str, int]],
        normaliser: GraphNormaliser,
    ) -> None:
        self.encoders = encoders
        self.references = references
        self.normaliser = normaliser

    def __len__(self) -> int:
        return len(self.references)

    def _get_sample(self, position: int) -> GraphSample:
        run_id, snapshot_index = self.references[position]

        sample = self.encoders[run_id].encode_snapshot(
            snapshot_index,
            include_target=True,
        )
        return self.normaliser.transform(sample)

    def __getitem__(
        self,
        position: int | slice,
    ) -> GraphSample | list[GraphSample]:
        if isinstance(position, slice):
            return [
                self._get_sample(i)
                for i in range(*position.indices(len(self)))
            ]

        if position < 0:
            position += len(self.references)

        if position < 0 or position >= len(self.references):
            raise IndexError(position)

        return self._get_sample(position)

class LazyMultiRunTemporalSamples(Sequence[TemporalGraphSample]):
    """Lazily build temporal windows contained within individual runs."""

    def __init__(
        self,
        encoders: dict[str, GraphFeatureEncoder],
        references: list[tuple[str, int]],
        normaliser: GraphNormaliser,
        history_length: int = 4,
    ) -> None:
        if history_length < 1:
            raise ValueError("history_length must be at least 1.")

        self.encoders = encoders
        self.references = references
        self.normaliser = normaliser
        self.history_length = history_length

    def __len__(self) -> int:
        return len(self.references)

    def _get_sample(self, position: int) -> TemporalGraphSample:
        run_id, start_index = self.references[position]
        encoder = self.encoders[run_id]

        inputs = tuple(
            self.normaliser.transform(
                encoder.encode_snapshot(
                    snapshot_index,
                    include_target=True,
                )
            )
            for snapshot_index in range(
                start_index,
                start_index + self.history_length,
            )
        )

        return TemporalGraphSample(inputs=inputs)

    def __getitem__(
        self,
        position: int | slice,
    ) -> TemporalGraphSample | list[TemporalGraphSample]:
        if isinstance(position, slice):
            return [
                self._get_sample(i)
                for i in range(*position.indices(len(self)))
            ]

        if position < 0:
            position += len(self.references)

        if position < 0 or position >= len(self.references):
            raise IndexError(position)

        return self._get_sample(position)