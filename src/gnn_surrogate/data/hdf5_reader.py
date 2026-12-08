# gnn_surrogate/src/gnn_surrogate/data/hdf5_reader.py


"""Read SWE simulation data from HDF5 output files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


class HDF5SWEReader:
    """Read SWE fields, mesh data, forcing and metadata from an HDF5 file."""

    FIELD_NAMES = ("h", "hu", "hv")

    FORCING_NAMES = (
        "coastal_water_level_m",
        "river_depth_m",
        "river_discharge_m3_s",
    )

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

        if not self.path.is_file():
            raise FileNotFoundError(f"HDF5 file not found: {self.path}")

        self._file: h5py.File = h5py.File(self.path, "r")
        self._closed = False

        try:
            self._check_required_datasets()
        except Exception:
            self.close()
            raise

    def _ensure_open(self) -> None:
        """Raise an error if the HDF5 file has been closed."""
        if self._closed:
            raise RuntimeError("The HDF5SWEReader is closed.")

    def _dataset(self, path: str) -> h5py.Dataset:
        """Return a dataset after verifying its HDF5 object type."""
        self._ensure_open()

        obj = self._file.get(path)

        if not isinstance(obj, h5py.Dataset):
            raise ValueError(
                f"Expected an HDF5 dataset at '{path}' "
                f"in {self.path}."
            )

        return obj

    def _check_required_datasets(self) -> None:
        """Validate required datasets and their spatial dimensions."""
        required = (
            "time",
            "step",
            "fields/h",
            "fields/hu",
            "fields/hv",
            "mesh/bathymetry",
            "mesh/x",
            "mesh/y",
            "config/json",
        )

        missing = [
            name
            for name in required
            if name not in self._file
        ]

        if missing:
            raise ValueError(
                f"Missing required HDF5 datasets in {self.path}: {missing}"
            )

        time_dataset = self._dataset("time")
        step_dataset = self._dataset("step")

        if time_dataset.ndim != 1 or time_dataset.shape[0] == 0:
            raise ValueError("'time' must be a non-empty one-dimensional dataset.")

        n_snapshots = int(time_dataset.shape[0])

        if step_dataset.shape != (n_snapshots,):
            raise ValueError("'step' and 'time' lengths do not match.")

        for name in self.FIELD_NAMES:
            dataset = self._dataset(f"fields/{name}")
            shape = dataset.shape

            if (
                dataset.ndim != 3
                or shape[0] != n_snapshots
            ):
                raise ValueError(
                    f"Invalid shape for fields/{name}: {shape}. "
                    f"Expected (n_snapshots, ny, nx)."
                )

        field_shape = self._dataset("fields/h").shape[1:]
        bed_shape = self._dataset("mesh/bathymetry").shape

        if len(bed_shape) != 2 or field_shape != bed_shape:
            raise ValueError(
                f"Field grid {field_shape} does not match "
                f"bathymetry grid {bed_shape}."
            )

        if self._dataset("mesh/x").shape != (field_shape[1],):
            raise ValueError("Mesh x coordinates do not match grid width.")

        if self._dataset("mesh/y").shape != (field_shape[0],):
            raise ValueError("Mesh y coordinates do not match grid height.")

        # Validate the configuration dataset type and scalar shape.
        config_dataset = self._dataset("config/json")

        if config_dataset.shape != ():
            raise ValueError("'config/json' must be a scalar dataset.")

    @property
    def n_snapshots(self) -> int:
        """Return the number of saved simulation snapshots."""
        return int(self._dataset("time").shape[0])

    @property
    def grid_shape(self) -> tuple[int, int]:
        """Return the spatial grid shape as (ny, nx)."""
        shape = self._dataset("fields/h").shape
        return int(shape[1]), int(shape[2])

    @property
    def times(self) -> FloatArray:
        """Read the simulation timestamps."""
        return np.asarray(
            self._dataset("time")[:],
            dtype=np.float64,
        )

    @property
    def steps(self) -> IntArray:
        """Read the solver-step numbers."""
        return np.asarray(
            self._dataset("step")[:],
            dtype=np.int64,
        )

    @property
    def bathymetry(self) -> FloatArray:
        """Read the static bed-elevation grid."""
        return np.asarray(
            self._dataset("mesh/bathymetry")[:],
            dtype=np.float64,
        )

    @property
    def x(self) -> FloatArray:
        """Read the x coordinates of grid-cell centres."""
        return np.asarray(
            self._dataset("mesh/x")[:],
            dtype=np.float64,
        )

    @property
    def y(self) -> FloatArray:
        """Read the y coordinates of grid-cell centres."""
        return np.asarray(
            self._dataset("mesh/y")[:],
            dtype=np.float64,
        )

    @property
    def metadata(self) -> dict[str, Any]:
        """Read the JSON configuration stored in the HDF5 file."""
        raw = self._dataset("config/json")[()]

        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")

        if not isinstance(raw, str):
            raise ValueError(
                "Configuration JSON is not stored as text."
            )

        try:
            result: Any = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid configuration JSON in {self.path}."
            ) from exc

        if not isinstance(result, dict):
            raise ValueError(
                "Configuration JSON must contain a JSON object."
            )

        return result

    def read_snapshot(self, index: int) -> dict[str, Any]:
        """Read one snapshot, including fields, time, step and forcing."""
        n_snapshots = self.n_snapshots

        if not 0 <= index < n_snapshots:
            raise IndexError(
                f"Snapshot index {index} is outside "
                f"0..{n_snapshots - 1}."
            )

        time_value = self._dataset("time")[index]
        step_value = self._dataset("step")[index]

        result: dict[str, Any] = {
            "index": index,
            "time": float(time_value),
            "step": int(step_value),
        }

        for name in self.FIELD_NAMES:
            field = self._dataset(f"fields/{name}")[index]
            result[name] = np.asarray(field, dtype=np.float64)

        forcing: dict[str, float] = {}

        if "forcing" in self._file:
            for name in self.FORCING_NAMES:
                dataset_path = f"forcing/{name}"

                if dataset_path in self._file:
                    forcing_value = self._dataset(dataset_path)[index]
                    forcing[name] = float(forcing_value)

        result["forcing"] = forcing
        return result

    def field_is_finite(self, name: str) -> bool:
        """Check a field for NaN or infinite values in chunks."""
        if name not in self.FIELD_NAMES:
            raise ValueError(f"Unknown SWE field: {name}")

        dataset = self._dataset(f"fields/{name}")
        chunk_size = 10

        for start in range(0, self.n_snapshots, chunk_size):
            stop = min(start + chunk_size, self.n_snapshots)
            chunk = np.asarray(dataset[start:stop])

            if not np.all(np.isfinite(chunk)):
                return False

        return True

    def close(self) -> None:
        """Close the underlying HDF5 file."""
        if not self._closed:
            self._file.close()
            self._closed = True

    def __enter__(self) -> HDF5SWEReader:
        """Allow use as a context manager."""
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: Any,
    ) -> None:
        """Close the file when leaving a context manager."""
        self.close()
