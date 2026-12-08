
"""Shared lifecycle and setup for surrogate simulation runners."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from coastal_swe.state import SWEState
from gnn_surrogate.graph.builder import GraphBuilder
from gnn_surrogate.graph.boundaries import build_boundary_mask


Forcing = dict[str, float]
ForcingProvider = Callable[[], Forcing]
InputUpdate = Callable[[datetime, float], None]


@dataclass
class SurrogateStateView:
    """Minimal simulation-like object expected by Renderer2D."""

    mesh: Any
    state: SWEState
    time: float = 0.0
    step: int = 0
    cfl: float = 0.4
    max_timestep: float = 1.0
    boundary_manager: Any = None
    manning_n: float = 0.0
    defence_mapping: Any = None
    rainfall_source: Any = None
    infiltration_source: Any = None
    snapshot_callback: Any = None


class BaseSurrogateRunner(ABC):
    """Shared simulation lifecycle for different surrogate model types."""

    FORCING_NAMES = (
        "coastal_water_level_m",
        "river_depth_m",
        "river_discharge_m3_s",
    )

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
        if prediction_interval <= 0:
            raise ValueError("prediction_interval must be positive.")
        if mode not in ("live", "scenario"):
            raise ValueError("mode must be 'live' or 'scenario'.")
        if max_steps_per_update < 1:
            raise ValueError("max_steps_per_update must be at least 1.")
        if speed <= 0:
            raise ValueError("speed must be positive.")

        if device is None:
            try:
                device = next(model.parameters()).device
            except StopIteration:
                device = torch.device(
                    "cuda" if torch.cuda.is_available() else "cpu"
                )

        self.last_normalised_output_min: float | None = None
        self.last_normalised_output_max: float | None = None

        self.device = device
        self.model = model.to(self.device)
        self.model.eval()

        self.prediction_interval = float(prediction_interval)
        self.clock = clock
        self.end_time = end_time
        self.mode = mode
        self.max_steps_per_update = int(max_steps_per_update)
        self.speed = float(speed)
        self.paused = False
        self.running = False
        self._time_budget = 0.0
        self.input_update = input_update
        self.forcing_provider = forcing_provider

        state_copy = deepcopy(initial_simulation.state)

        self.simulation = SurrogateStateView(
            mesh=initial_simulation.mesh,
            state=state_copy,
            time=float(initial_simulation.time),
            step=int(initial_simulation.step),
            cfl=float(getattr(initial_simulation, "cfl", 0.4)),
            max_timestep=float(
                getattr(
                    initial_simulation,
                    "max_timestep",
                    prediction_interval,
                )
            ),
            boundary_manager=getattr(
                initial_simulation, "boundary_manager", None
            ),
            manning_n=float(getattr(initial_simulation, "manning_n", 0.0)),
            defence_mapping=getattr(
                initial_simulation, "defence_mapping", None
            ),
            rainfall_source=getattr(
                initial_simulation, "rainfall_source", None
            ),
            infiltration_source=getattr(
                initial_simulation, "infiltration_source", None
            ),
            snapshot_callback=None,
        )

        stats_path = Path(normalisation_path)
        if not stats_path.is_file():
            raise FileNotFoundError(
                f"Normalisation statistics not found: {stats_path}"
            )

        with np.load(stats_path) as stats:
            required = (
                "node_mean",
                "node_scale",
                "global_mean",
                "global_scale",
                "edge_mean",
                "edge_scale",
            )
            missing = [name for name in required if name not in stats]
            if missing:
                raise ValueError(
                    "Normalisation file is missing required arrays: "
                    f"{missing}"
                )

            self.node_mean = np.asarray(
                stats["node_mean"], dtype=np.float64
            ).copy()
            self.node_scale = np.asarray(
                stats["node_scale"], dtype=np.float64
            ).copy()
            self.global_mean = np.asarray(
                stats["global_mean"], dtype=np.float64
            ).copy()
            self.global_scale = np.asarray(
                stats["global_scale"], dtype=np.float64
            ).copy()
            self.edge_mean = np.asarray(
                stats["edge_mean"], dtype=np.float64
            ).copy()
            self.edge_scale = np.asarray(
                stats["edge_scale"], dtype=np.float64
            ).copy()

        mesh = self.simulation.mesh
        self.topology = GraphBuilder(
            np.asarray(mesh.x, dtype=np.float64),
            np.asarray(mesh.y, dtype=np.float64),
        ).topology

        ny, nx = self.simulation.state.h.shape
        if (ny, nx) != tuple(mesh.shape):
            raise ValueError("State shape does not match the mesh.")
        if self.topology.n_nodes != ny * nx:
            raise ValueError(
                "Graph topology node count does not match the state grid."
            )

        self.boundary_mask_flat = build_boundary_mask(
            nx=nx,
            ny=ny,
            boundary_sections=boundary_sections,
            raster_width=reference_raster_width,
            raster_height=reference_raster_height,
        ).reshape(-1)

        self.bathymetry_flat = np.asarray(
            self.simulation.state.bathymetry,
            dtype=np.float64,
        ).reshape(-1).copy()

        self._check_statistics()

    def _check_statistics(self) -> None:
        expected_shapes = {
            "node_mean": (7,),
            "node_scale": (7,),
            "global_mean": (3,),
            "global_scale": (3,),
            "edge_mean": (3,),
            "edge_scale": (3,),
        }

        for name, expected in expected_shapes.items():
            actual = getattr(self, name).shape
            if actual != expected:
                raise ValueError(
                    f"Expected {name} shape {expected}, got {actual}."
                )

        if (
            np.any(self.node_scale <= 0)
            or np.any(self.global_scale <= 0)
            or np.any(self.edge_scale <= 0)
        ):
            raise ValueError("Normalisation scales must be positive.")

    @property
    def finished(self) -> bool:
        return (
            self.end_time is not None
            and self.simulation.time >= self.end_time
        )

    @property
    def model_datetime(self) -> datetime | None:
        if self.clock is None:
            return None
        return self.clock.datetime_at(self.simulation.time)

    def toggle_pause(self) -> None:
        self.paused = not self.paused

    def update(self, elapsed_seconds: float) -> None:
        if elapsed_seconds < 0:
            raise ValueError("elapsed_seconds cannot be negative.")
        if self.paused or self.finished:
            return

        if self.mode == "live":
            self._time_budget += elapsed_seconds * self.speed
            count = 0

            while (
                self._time_budget + 1e-12 >= self.prediction_interval
                and not self.finished
                and count < self.max_steps_per_update
            ):
                dt = self._predict_one_interval()
                if dt <= 0:
                    break

                self._time_budget = max(0.0, self._time_budget - dt)
                count += 1
        else:
            for _ in range(self.max_steps_per_update):
                if self.finished:
                    break

                dt = self._predict_one_interval()
                if dt <= 0:
                    break

    @abstractmethod
    def _predict_one_interval(self) -> float:
        """Predict one interval and update the runner-owned state."""
        raise NotImplementedError
