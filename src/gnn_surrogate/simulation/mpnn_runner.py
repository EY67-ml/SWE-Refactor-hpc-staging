"""Autoregressive GNN runner compatible with the SWE renderer lifecycle.

The runner exposes a simulation-like view whose state is owned by the GNN.
It never calls the numerical SWE Simulation.advance() method.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from gnn_surrogate.simulation.base import BaseSurrogateRunner
from gnn_surrogate.graph.builder import GraphBuilder
from gnn_surrogate.models.message_passing import MessagePassingGNN
from gnn_surrogate.graph.boundaries import build_boundary_mask


Forcing = dict[str, float]
ForcingProvider = Callable[[], Forcing]
InputUpdate = Callable[[datetime, float], None]


class GNNRunner(BaseSurrogateRunner):
    """Predict successive states using a message-passing GNN."""

    def __init__(
        self,
        initial_simulation: Any,
        *,
        model: torch.nn.Module,
        normalisation_path: Path,
        forcing_provider: ForcingProvider,
        prediction_interval: float = 25.0,
        clock: Any = None,
        end_time: float | None = None,
        mode: Literal["live", "scenario"] = "scenario",
        max_steps_per_update: int = 1,
        speed: float = 1.0,
        input_update: InputUpdate | None = None,
        device: torch.device | None = None,
        boundary_sections: tuple[tuple[int, int, int], ...]
        | list[tuple[int, int, int]],
        reference_raster_width: int = 500,
        reference_raster_height: int = 500,
    ) -> None:
        super().__init__(
            initial_simulation,
            model=model,
            normalisation_path=normalisation_path,
            forcing_provider=forcing_provider,
            prediction_interval=prediction_interval,
            clock=clock,
            end_time=end_time,
            mode=mode,
            max_steps_per_update=max_steps_per_update,
            speed=speed,
            input_update=input_update,
            device=device,
            boundary_sections=boundary_sections,
            reference_raster_width=reference_raster_width,
            reference_raster_height=reference_raster_height,
        )

    # Keep your existing _predict_one_interval() here.
    def _predict_one_interval(self) -> float:
        if self.finished:
            return 0.0

        dt = self.prediction_interval
        if self.end_time is not None:
            dt = min(dt, self.end_time - self.simulation.time)
        if dt <= 0:
            return 0.0

        if self.input_update is not None:
            if self.clock is None:
                raise ValueError("A SimulationClock is required when input_update is set.")
            self.input_update(self.clock.datetime_at(self.simulation.time), dt)

        forcing_values = self.forcing_provider()
        missing = [name for name in self.FORCING_NAMES if name not in forcing_values]
        if missing:
            raise ValueError(f"Forcing provider is missing features: {missing}")
        forcing = np.asarray(
            [forcing_values[name] for name in self.FORCING_NAMES],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(forcing)):
            raise ValueError("Global forcing values must all be finite.")

        state = self.simulation.state
        node_features = np.column_stack((
            np.asarray(state.h, dtype=np.float64).reshape(-1),
            np.asarray(state.hu, dtype=np.float64).reshape(-1),
            np.asarray(state.hv, dtype=np.float64).reshape(-1),
            self.bathymetry_flat,
            self.topology.x_normalised,
            self.topology.y_normalised,
            self.boundary_mask_flat,
        ))
        node_norm = (node_features - self.node_mean) / self.node_scale

        edge_norm = (
            np.asarray(self.topology.edge_features, dtype=np.float64) - self.edge_mean
        ) / self.edge_scale
        forcing_norm = (forcing - self.global_mean) / self.global_scale

        with torch.inference_mode():
            prediction_norm = self.model(
                torch.as_tensor(node_norm, dtype=torch.float32, device=self.device),
                torch.as_tensor(
                    self.topology.edge_index, dtype=torch.long, device=self.device
                ),
                torch.as_tensor(edge_norm, dtype=torch.float32, device=self.device),
                torch.as_tensor(
                    forcing_norm, dtype=torch.float32, device=self.device
                ),
            ).cpu().numpy().astype(np.float64)

        self.last_normalised_output_min = float(np.min(prediction_norm))
        self.last_normalised_output_max = float(np.max(prediction_norm))


        if prediction_norm.shape != (node_features.shape[0], 3):
            raise ValueError(
                f"Model returned shape {prediction_norm.shape}; expected "
                f"({node_features.shape[0]}, 3)."
            )

        prediction = prediction_norm * self.node_scale[:3] + self.node_mean[:3]


        ny, nx = state.h.shape
        predicted_h = np.maximum(prediction[:, 0].reshape(ny, nx), 0.0)
        predicted_hu = prediction[:, 1].reshape(ny, nx).copy()
        predicted_hv = prediction[:, 2].reshape(ny, nx).copy()

        # Do not allow momentum in dry cells to create undefined display speeds.
        dry = predicted_h <= 1e-8
        predicted_hu[dry] = 0.0
        predicted_hv[dry] = 0.0

        # Assign only to the GNN-owned copied state, never to initial_simulation.
        state.h = predicted_h
        state.hu = predicted_hu
        state.hv = predicted_hv
        self.simulation.time += dt
        self.simulation.step += 1
        return dt