# gnn_surrogate/src/gnn_surrogate/simulation/tgcn_runner.py


# gnn_surrogate/src/gnn_surrogate/simulation/tgcn_runner.py

"""Autoregressive T-GCN runner compatible with the SWE renderer lifecycle."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from gnn_surrogate.simulation.base import BaseSurrogateRunner


class TGCNRunner(BaseSurrogateRunner):
    """Run a trained TemporalGCN using a rolling history of SWE states.

    The runner owns a copied state and never advances the numerical SWE solver.
    Its temporal input contains `history_length` snapshots, each with node
    features and the corresponding normalised global forcing.
    """

    def __init__(
        self,
        initial_simulation: Any,
        *,
        model: torch.nn.Module,
        normalisation_path: Path,
        forcing_provider,
        history_length: int = 4,
        initial_history: list[tuple[np.ndarray, np.ndarray]] | None = None,
        **kwargs: Any,
    ) -> None:
        if history_length < 1:
            raise ValueError("history_length must be at least 1.")

        super().__init__(
            initial_simulation,
            model=model,
            normalisation_path=normalisation_path,
            forcing_provider=forcing_provider,
            **kwargs,
        )

        self.history_length = int(history_length)
        self._node_history: deque[np.ndarray] = deque(
            maxlen=self.history_length
        )
        self._forcing_history: deque[np.ndarray] = deque(
            maxlen=self.history_length
        )

        if initial_history is not None:
            if len(initial_history) != self.history_length:
                raise ValueError(
                    "initial_history must contain exactly "
                    f"{self.history_length} snapshots."
                )

            for node_features, forcing in initial_history:
                node_features = np.asarray(
                    node_features, dtype=np.float64
                )
                forcing = np.asarray(forcing, dtype=np.float64)

                if node_features.shape != (self.topology.n_nodes, 7):
                    raise ValueError(
                        "Each initial node snapshot must have shape "
                        f"({self.topology.n_nodes}, 7); "
                        f"got {node_features.shape}."
                    )
                if forcing.shape != (3,):
                    raise ValueError(
                        "Each initial forcing vector must have shape (3,)."
                    )
                if not (
                    np.all(np.isfinite(node_features))
                    and np.all(np.isfinite(forcing))
                ):
                    raise ValueError(
                        "Initial history contains non-finite values."
                    )

                self._node_history.append(node_features.copy())
                self._forcing_history.append(forcing.copy())

        else:
            # Cold-start bootstrap: repeat the initial state and initial
            # forcing. Prefer genuine consecutive snapshots when available.
            node_features = self._make_node_features()
            forcing = self._read_forcing()

            for _ in range(self.history_length):
                self._node_history.append(node_features.copy())
                self._forcing_history.append(forcing.copy())

        self._check_temporal_model()

    def _check_temporal_model(self) -> None:
        """Check the model's declared input dimensions when available."""
        node_channels = getattr(self.model, "node_channels", None)
        global_channels = getattr(self.model, "global_channels", None)

        if node_channels is not None and node_channels != 7:
            raise ValueError(
                f"T-GCN expects {node_channels} node channels, "
                "but this runner supplies 7."
            )
        if global_channels is not None and global_channels != 3:
            raise ValueError(
                f"T-GCN expects {global_channels} global channels, "
                "but this runner supplies 3."
            )

    def _make_node_features(self) -> np.ndarray:
        """Build raw seven-channel node features from the current state."""
        state = self.simulation.state

        return np.column_stack((
            np.asarray(state.h, dtype=np.float64).reshape(-1),
            np.asarray(state.hu, dtype=np.float64).reshape(-1),
            np.asarray(state.hv, dtype=np.float64).reshape(-1),
            self.bathymetry_flat,
            self.topology.x_normalised,
            self.topology.y_normalised,
            self.boundary_mask_flat,
        ))

    def _read_forcing(self) -> np.ndarray:
        """Read and validate the three global forcing values."""
        values = self.forcing_provider()

        missing = [
            name for name in self.FORCING_NAMES if name not in values
        ]
        if missing:
            raise ValueError(
                f"Forcing provider is missing features: {missing}"
            )

        forcing = np.asarray(
            [values[name] for name in self.FORCING_NAMES],
            dtype=np.float64,
        )
        if forcing.shape != (3,) or not np.all(np.isfinite(forcing)):
            raise ValueError(
                "Global forcing values must be three finite numbers."
            )

        return forcing

    def _predict_one_interval(self) -> float:
        """Predict one interval from the current temporal history."""
        if self.finished:
            return 0.0

        dt = self.prediction_interval
        if self.end_time is not None:
            dt = min(dt, self.end_time - self.simulation.time)
        if dt <= 0.0:
            return 0.0

        if self.input_update is not None:
            if self.clock is None:
                raise ValueError(
                    "A SimulationClock is required when input_update is set."
                )
            self.input_update(
                self.clock.datetime_at(self.simulation.time), dt
            )

        # The newest history entry must describe the state at the current
        # simulation time, including its current global forcing.
        current_features = self._make_node_features()
        current_forcing = self._read_forcing()

        if self._node_history:
            self._node_history[-1] = current_features.copy()
            self._forcing_history[-1] = current_forcing.copy()

        node_sequence = np.stack(tuple(self._node_history), axis=0)
        forcing_sequence = np.stack(tuple(self._forcing_history), axis=0)

        if node_sequence.shape != (
            self.history_length, self.topology.n_nodes, 7
        ):
            raise ValueError(
                f"Unexpected node history shape: {node_sequence.shape}"
            )
        if forcing_sequence.shape != (self.history_length, 3):
            raise ValueError(
                f"Unexpected forcing history shape: {forcing_sequence.shape}"
            )

        node_sequence = (
            node_sequence - self.node_mean
        ) / self.node_scale
        forcing_sequence = (
            forcing_sequence - self.global_mean
        ) / self.global_scale

        node_tensor = torch.as_tensor(
            node_sequence, dtype=torch.float32, device=self.device
        )
        forcing_tensor = torch.as_tensor(
            forcing_sequence, dtype=torch.float32, device=self.device
        )
        edge_index_tensor = torch.as_tensor(
            self.topology.edge_index,
            dtype=torch.long,
            device=self.device,
        )

        with torch.inference_mode():
            prediction_norm = self.model(
                node_tensor,
                edge_index_tensor,
                forcing_tensor,
            ).cpu().numpy().astype(np.float64)

        self.last_normalised_output_min = float(np.min(prediction_norm))
        self.last_normalised_output_max = float(np.max(prediction_norm))

        expected_shape = (self.topology.n_nodes, 3)
        if prediction_norm.shape != expected_shape:
            raise ValueError(
                f"T-GCN returned {prediction_norm.shape}; "
                f"expected {expected_shape}."
            )

        prediction = (
            prediction_norm * self.node_scale[:3]
            + self.node_mean[:3]
        )

        state = self.simulation.state
        ny, nx = state.h.shape

        predicted_h = np.maximum(
            prediction[:, 0].reshape(ny, nx), 0.0
        )
        predicted_hu = prediction[:, 1].reshape(ny, nx).copy()
        predicted_hv = prediction[:, 2].reshape(ny, nx).copy()

        dry = predicted_h <= 1e-8
        predicted_hu[dry] = 0.0
        predicted_hv[dry] = 0.0

        # Commit the predicted state to the runner-owned simulation view.
        state.h = predicted_h
        state.hu = predicted_hu
        state.hv = predicted_hv
        self.simulation.time += dt
        self.simulation.step += 1

        # Append the new prediction so the next call can use it as history.
        # Its forcing is provisional until the provider is evaluated at the
        # next simulation time.
        predicted_features = self._make_node_features()
        self._node_history.append(predicted_features)
        self._forcing_history.append(current_forcing.copy())

        return dt
