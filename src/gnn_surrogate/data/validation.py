# gnn_surrogate/src/gnn_surrogate/data/validation.py


"""Validation checks for HDF5 SWE simulation outputs."""

from __future__ import annotations

from typing import Any

import numpy as np

from gnn_surrogate.data.hdf5_reader import HDF5SWEReader


def validate_reader(reader: HDF5SWEReader) -> list[str]:
    """Return validation errors; an empty list means checks passed."""
    errors: list[str] = []

    times = reader.times
    steps = reader.steps

    if times.size == 0:
        return ["No snapshots found."]

    if not np.all(np.isfinite(times)):
        errors.append("Time array contains non-finite values.")

    if not np.all(np.isfinite(steps)):
        errors.append("Step array contains non-finite values.")

    if times.size > 1 and np.any(np.diff(times) <= 0):
        errors.append("Snapshot times are not strictly increasing.")

    if steps.size > 1 and np.any(np.diff(steps) <= 0):
        errors.append("Solver steps are not strictly increasing.")

    
    for name in reader.FIELD_NAMES:
        if not reader.field_is_finite(name):
            errors.append(
                f"Field {name} contains non-finite values."
            )


    bed = reader.bathymetry

    if not np.all(np.isfinite(bed)):
        errors.append("Bathymetry contains non-finite values.")

    return errors



