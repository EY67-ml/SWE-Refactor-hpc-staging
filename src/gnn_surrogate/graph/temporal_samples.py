# gnn_surrogate/src/gnn_surrogate/graph/temporal_samples.py

from __future__ import annotations

from dataclasses import dataclass

from gnn_surrogate.graph.features import GraphSample


@dataclass(frozen=True)
class TemporalGraphSample:
    """Consecutive graph samples predicting the next SWE state."""

    inputs: tuple[GraphSample, ...]

    def __post_init__(self) -> None:
        if not self.inputs:
            raise ValueError("A temporal sample needs input snapshots.")

        for current, following in zip(
            self.inputs,
            self.inputs[1:],
        ):
            if current.next_time != following.time:
                raise ValueError(
                    "Input snapshots must be consecutive."
                )

    @property
    def target_sample(self) -> GraphSample:
        """The final input sample contains the next-state target."""
        return self.inputs[-1]

        